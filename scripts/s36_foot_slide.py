"""
[추가 실험 Z] 발 미끄러짐 줄이기: 디딘 발이 안 움직이도록 몸 전체의 수평 이동 경로를 고친다 (GEM-X + 높이 복원 + 규칙 c 위에서)

왜: GEM-X는 자세(엉덩이 기준 관절 위치)는 정확한데 세계 좌표에서 발이 미끄러진다 (정답 16.8, GEM-X 53.8 cm/s).
    자세가 맞는데 발이 미끄러진다면 틀린 것은 몸 전체의 이동 경로다 → 다리를 구부려 발을 붙잡지 말고 이동 경로를 고친다.
    계획과 결과: docs/mocap/mocap_extension.md 의 Z

닿음 판정 (세계 좌표, 발마다): 뒤꿈치·발끝 중 낮은 점이 바닥(y=0)에서 5cm 안이고 발목 수평 속도 0.5 m/s 미만, 3프레임 이상
비교 대상 (base에 하나씩)
  base : GEM-X + 높이 복원(추정기 자신의 2D 투영) + 공중 규칙 c
  F1   [주 변경] 이동 경로 고치기: 디딘 발목의 수평 속도만큼 몸 전체의 수평 이동을 빼서 누적 (두 발이면 평균)
         관절끼리의 상대 위치와 관절 회전은 그대로 → 자세 지표는 정의상 안 변하고, BVH에는 골반 위치만 바꿔 넣으면 된다
  F2   [탐색] F1 + motion_post.foot_lock (엉덩이 고정, 무릎 2관절 IK, 3프레임에 걸쳐 서서히)
  F3   [탐색] motion_post.foot_lock 만
지표: s22 evaluate 그대로 (발 미끄러짐, MPJPE, PA-MPJPE, 가속도 오차, 골반 높이 RMSE) + 이동 경로 RMSE
      (골반의 수평 경로를 정답 경로에 수직축 회전과 이동으로 맞춘 뒤의 거리) + 닿음 판정의 정밀도·재현율(정답 디딤 대비)

사용: python s36_foot_slide.py                 # 원래 30시퀀스 → results/capture/foot_slide.json, .md
      python s36_foot_slide.py --set aist_new  # 확인용 새 30시퀀스 → results/capture/foot_slide_new.json, .md
      python s36_foot_slide.py --diagnose      # 사후 진단 (계획에 없던 것) → results/capture/foot_slide_diag.json
"""
import argparse
import json
import shutil
import warnings
from pathlib import Path

import numpy as np

import motion_post as pp
import s17_gt_eval as ev
import s22_hybrid as hy
from common import DATA_DIR, RESULTS_DIR
from s26_flight_fix import height_with_rule
from s32_flight_confirm import gemx_mp33_dir

VARIANTS = ["base", "F1", "F2", "F3", "T1", "T1F1"]
KO = {"base": "base: GEM-X + 높이 복원 + 규칙 c", "F1": "F1 이동 경로 고치기 (주 변경)", "F2": "F2 = F1 + 다리 IK (탐색)", "F3": "F3 다리 IK만 (탐색)",
      "T1": "T1 고정 카메라 경로만 (실험 Z2, 참고)", "T1F1": "T1 → F1 (실험 Z2의 주 변경)"}
KEYS = ["foot_slide", "mpjpe_cam_all", "pa_mpjpe_all", "accel", "height_rmse", "traj_rmse"]
KEY_KO = {"foot_slide": "발 미끄러짐 [cm/s]", "mpjpe_cam_all": "MPJPE [mm]", "pa_mpjpe_all": "PA-MPJPE [mm]", "accel": "가속도 오차 [m/s²]",
          "height_rmse": "골반 높이 RMSE [cm]", "traj_rmse": "이동 경로 RMSE [cm]"}
CONTACT_H, CONTACT_V, CONTACT_MIN = 0.05, 0.5, 3      # 5cm, 0.5 m/s, 3프레임 (지표의 정답 디딤 기준과 같은 숫자)
SETS = {"aist": ("aist_keypoints", "aist_gt", "aist", "foot_slide"), "aist_new": ("aist_keypoints_new", "aist_gt_new", "aist_new", "foot_slide_new"),
        "aist_jump": ("aist_keypoints_jump", "aist_gt_jump", "aist_jump", "foot_slide_jump")}


def world_contact(W, fps):
    """세계 좌표 (T,33,3, y 위, 바닥 y=0)에서 발마다 디딤 여부 (T,2) = 왼발, 오른발"""
    out = []
    for _, _, a, (heel, toe) in pp.LEGS:
        low = W[:, [heel, toe], 1].min(1)
        speed = np.linalg.norm(np.gradient(W[:, a][:, [0, 2]], axis=0), axis=1) * fps
        c = (low < CONTACT_H) & (speed < CONTACT_V)
        for s, e in pp.runs_of(c):
            if e - s + 1 < CONTACT_MIN:
                c[s:e + 1] = False
        out.append(c)
    return np.stack(out, 1)


def fix_trajectory(W, contact):
    """디딘 발목이 안 움직이도록 몸 전체를 수평으로 옮긴다. 반환: 고친 세계 좌표, 옮긴 양 (T,3)"""
    ank = W[:, [pp.L_ANKLE, pp.R_ANKLE]][:, :, [0, 2]]              # (T,2발,2)
    step = np.zeros((len(W), 2))
    for t in range(1, len(W)):
        both = contact[t] & contact[t - 1]                           # 앞 프레임에서도 디뎌 있던 발만
        if both.any():
            step[t] = -(ank[t, both] - ank[t - 1, both]).mean(0)
    shift = np.zeros((len(W), 3))
    shift[:, [0, 2]] = np.cumsum(step, axis=0)
    return W + shift[:, None], shift


def static_camera_path(W, C, R):
    """[실험 Z2의 T1] 수평 이동 경로를 카메라 좌표의 골반 경로로 바꾼다 (카메라가 고정일 때만 맞다).
    W: 세계 좌표 (T,33,3), C: 카메라 좌표 (T,33,3), R: 프레임마다의 세계→카메라 회전 (T,3,3, 행벡터 기준 w @ R = c)
    카메라 좌표의 골반 위치를 회전의 평균(시퀀스에 하나)으로 세계 방향으로 돌리고, 그 수평 성분만 쓴다.
    반환: 고친 세계 좌표, 옮긴 양 (T,3)"""
    U, _, Vt = np.linalg.svd(R.mean(0))
    R0 = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt     # 회전 행렬들의 평균에 가장 가까운 회전
    hips = [pp.L_HIP, pp.R_HIP]
    pc = C[:, hips].mean(1) @ R0.T                                       # 카메라 좌표의 골반 경로를 세계 방향으로
    pw = W[:, hips].mean(1)
    shift = np.zeros((len(W), 3))
    shift[:, [0, 2]] = (pc - pc[0])[:, [0, 2]] - (pw - pw[0])[:, [0, 2]]
    return W + shift[:, None], shift


def rigid2d_rmse(P, Q):
    """수평 경로 P를 Q에 회전(뒤집기 없음)과 이동으로 맞춘 뒤의 RMSE"""
    A, B = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(A.T @ B)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    return float(np.sqrt(np.mean(np.sum((A @ (U @ D @ Vt) - B) ** 2, axis=1))))


def run(set_name):
    kp_name, gt_name, out_name, tag = SETS[set_name]
    data = DATA_DIR
    kp_dir, gt_dir, src = data / kp_name / "fps30", data / gt_name, data / "gemx_out" / out_name
    thr_c = json.load(open(RESULTS_DIR / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]
    thr = dict(fast=thr_c["fast_ankle_speed_mps"], rot=thr_c["rot_yaw_rate_dps"])
    seqs, excluded = [], {}
    for s in (gt_dir / "subset.txt").read_text().split():             # 빼는 규칙은 s32와 같다
        if not (kp_dir / f"{s}.npz").exists():
            excluded[s] = "MediaPipe 키포인트 없음"
        elif len(ev.load_sequence(s, kp_dir, gt_dir)["frames"]) < 30:
            excluded[s] = "MediaPipe 검출 30프레임 미만"
        elif not (src / (s.replace("_cAll_", "_c01_") + ".npz")).exists():
            excluded[s] = "GEM-X 결과 없음"
        else:
            seqs.append(s)
    stash = {}

    def extra(W, info):
        fps = info["fps"]
        h, _, _ = height_with_rule(hy.to_npz_frame(W, info["R"]), info["img_gv"], fps, "c", W)
        base = hy.set_pelvis_height(W, h)
        contact = world_contact(base, fps)
        f1, _ = fix_trajectory(base, contact)
        worlds = dict(base=base, F1=f1, F2=pp.foot_lock(f1, contact, fps)[0], F3=pp.foot_lock(base, contact, fps)[0])
        t1, _ = static_camera_path(base, info["C"], info["R"])              # 실험 Z2
        contact_t1 = world_contact(t1, fps)
        worlds.update(T1=t1, T1F1=fix_trajectory(t1, contact_t1)[0])
        stash[info["seq"]] = (worlds, contact, info["keep"], contact_t1)
        return worlds

    tmp = gemx_mp33_dir(src)
    orig = hy.smplx_to_mp33
    per = {}
    try:
        hy.smplx_to_mp33, hy.EXTRA_WORLDS = (lambda J, names: J), extra
        for s in seqs:
            r = hy.evaluate(s, kp_dir, gt_dir, tmp, thr)
            worlds, contact, keep, contact_t1 = stash.pop(s)
            # 정답 쪽: s22.evaluate 와 같은 프레임 맞추기
            d = ev.load_sequence(s, kp_dir, gt_dir)
            t = np.arange(d["frames"].min(), d["frames"].max() + 1)
            gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)[keep]
            det = np.isin(t, d["frames"])[keep]
            g = d["gt"][gi] / 100.0
            gt_path = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
            gt_c = hy.gt_foot_contact(d["gt"])[gi]
            pc, pc1 = contact[keep], contact_t1[keep]
            o = dict(n_eval=r["n_eval"], gt_slide=r["gt_slide"], variants={},
                     contact=dict(tp=int((pc & gt_c)[det].sum()), n_pred=int(pc[det].sum()), n_gt=int(gt_c[det].sum()), n=int(det.sum()) * 2),
                     contact_t1=dict(tp=int((pc1 & gt_c)[det].sum()), n_pred=int(pc1[det].sum()), n_gt=int(gt_c[det].sum()), n=int(det.sum()) * 2))
            for v in VARIANTS:
                m = r["variants"][v]
                path = worlds[v][keep][:, hy.HIPS].mean(1)[:, [0, 2]]
                o["variants"][v] = dict(foot_slide=m["foot_slide"], mpjpe_cam_all=m["mpjpe_cam_all"], pa_mpjpe_all=m["pa_mpjpe_all"],
                                        accel=m["accel"], height_rmse=m["height_rmse"], traj_rmse=rigid2d_rmse(path[det], gt_path[det]) * 100)
            o["g0_slide"] = r["variants"]["G0"]["foot_slide"]
            per[s] = o
            print(f"{s}: 미끄러짐 base {o['variants']['base']['foot_slide'] or float('nan'):.1f} → F1 {o['variants']['F1']['foot_slide'] or float('nan'):.1f} cm/s, "
                  f"경로 {o['variants']['base']['traj_rmse']:.1f} → {o['variants']['F1']['traj_rmse']:.1f} cm")
    finally:
        hy.smplx_to_mp33, hy.EXTRA_WORLDS = orig, None
        shutil.rmtree(tmp, ignore_errors=True)

    col = lambda v, k: {s: per[s]["variants"][v][k] for s in per}      # noqa: E731
    mean = lambda dct: float(np.mean([x for x in dct.values() if x is not None]))   # noqa: E731
    summ = dict(set=set_name, n=len(per), excluded=excluded, means={v: {k: mean(col(v, k)) for k in KEYS} for v in VARIANTS},
                minus_base={v: {k: ev.paired(col("base", k), col(v, k)) for k in KEYS} for v in VARIANTS[1:]},
                gt_slide=mean({s: per[s]["gt_slide"] for s in per}), g0_slide=mean({s: per[s]["g0_slide"] for s in per}),
                n_slide=sum(per[s]["variants"]["base"]["foot_slide"] is not None for s in per))
    c = {k: sum(per[s]["contact"][k] for s in per) for k in ("tp", "n_pred", "n_gt", "n")}
    summ["contact"] = dict(precision=c["tp"] / max(c["n_pred"], 1), recall=c["tp"] / max(c["n_gt"], 1), pred_ratio=c["n_pred"] / c["n"], gt_ratio=c["n_gt"] / c["n"])
    c1 = {k: sum(per[s]["contact_t1"][k] for s in per) for k in ("tp", "n_pred", "n_gt", "n")}
    summ["contact_t1"] = dict(precision=c1["tp"] / max(c1["n_pred"], 1), recall=c1["tp"] / max(c1["n_gt"], 1), pred_ratio=c1["n_pred"] / c1["n"])
    z2 = {k: ev.paired(col("F1", k), col("T1F1", k)) for k in KEYS}        # 실험 Z2: (T1 → F1) − (F1)
    same2 = all(z2[k]["ci"][0] <= 0 <= z2[k]["ci"][1] or abs(z2[k]["mean"]) < 1e-9 for k in ("mpjpe_cam_all", "pa_mpjpe_all", "accel", "height_rmse"))
    summ["T1F1_minus_F1"] = z2
    summ["verdict_z2"] = dict(slide_lower=z2["foot_slide"]["ci"][1] < 0, pose_same=bool(same2), traj_not_worse=z2["traj_rmse"]["ci"][0] <= 0)
    summ["verdict_z2"]["passed"] = all(summ["verdict_z2"].values())
    f1 = summ["minus_base"]["F1"]
    same = all(f1[k]["ci"][0] <= 0 <= f1[k]["ci"][1] or abs(f1[k]["mean"]) < 1e-9 for k in ("mpjpe_cam_all", "pa_mpjpe_all", "accel", "height_rmse"))
    summ["verdict"] = dict(slide_lower=f1["foot_slide"]["ci"][1] < 0, pose_same=bool(same), traj_not_worse=f1["traj_rmse"]["ci"][0] <= 0)
    summ["verdict"]["passed"] = all(summ["verdict"].values())
    res = dict(summary=summ, per_seq=per)
    out = RESULTS_DIR / "capture"
    json.dump(res, open(out / f"{tag}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(res, out / f"{tag}.md")
    print((out / f"{tag}.md").read_text(encoding="utf-8"))


def write_md(res, path):
    s = res["summary"]
    L = [f"# 발 미끄러짐 줄이기 (s36_foot_slide.py --set {s['set']})", "",
         f"AIST++ {s['n']}시퀀스 (발 미끄러짐은 정답 디딤 프레임이 10개 이상인 {s['n_slide']}시퀀스). 시퀀스 평균. "
         f"정답 발목으로 같은 방식으로 잰 발 미끄러짐은 {s['gt_slide']:.1f} cm/s, GEM-X 단독은 {s['g0_slide']:.1f} cm/s.", "",
         "| 비교 대상 | " + " | ".join(KEY_KO[k] for k in KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for v in VARIANTS:
        m = s["means"][v]
        L.append(f"| {KO[v]} | {m['foot_slide']:.1f} | {m['mpjpe_cam_all']:.1f} | {m['pa_mpjpe_all']:.1f} | {m['accel']:.1f} | {m['height_rmse']:.2f} | {m['traj_rmse']:.1f} |")
    L += ["", "짝 차이 (바꾼 것 − base, [ ]는 시퀀스 단위 부트스트랩 95% 구간, 괄호는 낮아진 시퀀스 수)", "",
          "| | " + " | ".join(KEY_KO[k] for k in KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for v in VARIANTS[1:]:
        cells = []
        for k in KEYS:
            p = s["minus_base"][v][k]
            nd = 2 if k == "height_rmse" else 1
            cells.append(f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}] ({p['n_lower']}/{p['n']})")
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    cells = []
    for k in KEYS:
        p = s["T1F1_minus_F1"][k]
        nd = 2 if k == "height_rmse" else 1
        cells.append(f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}] ({p['n_lower']}/{p['n']})")
    L.append("| (T1 → F1) − F1 [실험 Z2] | " + " | ".join(cells) + " |")
    c, vd = s["contact"], s["verdict"]
    L += ["", f"- 닿음 판정(추정값, 발·프레임 단위): 정밀도 {c['precision']:.2f}, 재현율 {c['recall']:.2f} (정답 디딤 대비). "
              f"디딤으로 본 비율 {c['pred_ratio']:.2f}, 정답의 디딤 비율 {c['gt_ratio']:.2f}.",
          f"- F1 판정: 발 미끄러짐 낮아짐 {vd['slide_lower']}, 자세·높이 지표 그대로 {vd['pose_same']}, 이동 경로 나빠지지 않음 {vd['traj_not_worse']} → "
          f"{'통과' if vd['passed'] else '통과 못 함'}"]
    c1, v2 = s["contact_t1"], s["verdict_z2"]
    L += [f"- T1 뒤의 닿음 판정: 정밀도 {c1['precision']:.2f}, 재현율 {c1['recall']:.2f}, 디딤으로 본 비율 {c1['pred_ratio']:.2f}.",
          f"- Z2 판정 ((T1 → F1) − F1): 발 미끄러짐 낮아짐 {v2['slide_lower']}, 자세·높이 지표 그대로 {v2['pose_same']}, 이동 경로 나빠지지 않음 {v2['traj_not_worse']} → "
          f"{'통과' if v2['passed'] else '통과 못 함'}"]
    if s["excluded"]:
        L.append(f"- 뺀 시퀀스: {s['excluded']}")
    Path(path).write_text("\n".join(L) + "\n")


def diagnose():
    """사후 진단 (계획에 없던 것, 원래 30시퀀스): 남은 미끄러짐이 어디서 오는지, GEM-X의 세계 이동 경로가 얼마나 틀렸는지
    1) 정답 디딤 프레임을 '내 판정도 디딤'과 '내 판정은 디딤 아님'으로 나눠 base와 F1의 발목 수평 속도를 따로 잰다
    2) 골반의 3D 경로를 정답 경로에 회전·이동으로 맞춘 RMSE: 추정기의 세계 좌표 경로와 카메라 좌표 경로 (카메라가 고정이면 둘은 같아야 한다)"""
    from s18_hmr_to_mediapipe import smplx_to_mp33
    from s28_gemx_to_mediapipe import soma_names_to_mp33
    data = DATA_DIR
    kp_dir, gt_dir = data / "aist_keypoints" / "fps30", data / "aist_gt"

    def rigid3d(P, Q):
        A, B = P - P.mean(0), Q - Q.mean(0)
        U, _, Vt = np.linalg.svd(A.T @ B)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        return float(np.sqrt(np.mean(np.sum((A @ (U @ D @ Vt) - B) ** 2, axis=1))) * 100)

    speeds = {k: [] for k in ("base_hit", "base_miss", "F1_hit", "F1_miss")}
    path = {k: [] for k in ("gemx_world", "gemx_cam", "gvhmr_world", "gvhmr_cam", "gt_range", "gemx_world_range", "gvhmr_world_range")}
    for s in (gt_dir / "subset.txt").read_text().split():
        d = ev.load_sequence(s, kp_dir, gt_dir)
        t = np.arange(d["frames"].min(), d["frames"].max() + 1)
        gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
        keep = gi < len(d["gt"])
        det = np.isin(t, d["frames"])[keep]
        g = d["gt"][gi[keep]] / 100.0
        gt_p = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)
        gt_c = hy.gt_foot_contact(d["gt"])[gi[keep]]
        path["gt_range"].append(float(np.ptp(gt_p[:, [0, 2]], axis=0).max() * 100))
        for est in ("gemx", "gvhmr"):
            z = np.load(data / f"{est}_out" / "aist" / (s.replace("_cAll_", "_c01_") + ".npz"))
            pos = np.searchsorted(z["src_frames"], d["src_frames"][t])
            if est == "gemx":
                C = soma_names_to_mp33(z["joints_incam"], z["joint_names"], y_down=True)[pos].astype(np.float64)
                W = soma_names_to_mp33(z["joints_global"], z["joint_names"], y_down=False)[pos].astype(np.float64)
            else:
                C = smplx_to_mp33(z["joints_incam"], z["joint_names"])[pos].astype(np.float64)
                W = smplx_to_mp33(z["joints_global"], z["joint_names"])[pos].astype(np.float64)
            pw, pc = W[keep][:, hy.HIPS].mean(1), C[keep][:, hy.HIPS].mean(1)
            path[f"{est}_world"].append(rigid3d(pw[det], gt_p[det]))
            path[f"{est}_cam"].append(rigid3d(pc[det], gt_p[det]))
            path[f"{est}_world_range"].append(float(np.ptp(pw[:, [0, 2]], axis=0).max() * 100))
            if est == "gemx":
                fps = d["fps"]
                R = hy.world_to_cam_rot(W, C)
                from s18_hmr_to_mediapipe import project
                img = project(C, z["K"])[..., :2].astype(np.float64)
                h, _, _ = height_with_rule(hy.to_npz_frame(W, R), img, fps, "c", W)
                base = hy.set_pelvis_height(W, h)
                contact = world_contact(base, fps)
                worlds = dict(base=base, F1=fix_trajectory(base, contact)[0])
                cons = det.copy()
                cons[1:] &= det[:-1]
                for name, Wx in worlds.items():
                    ank = Wx[keep][:, hy.ANKLES]
                    v = np.linalg.norm(np.diff(ank[:, :, [0, 2]], axis=0), axis=2) * fps * 100
                    m = gt_c[1:] & gt_c[:-1] & cons[1:, None]
                    pc_ = contact[keep]
                    hit = pc_[1:] & pc_[:-1]
                    speeds[f"{name}_hit"] += list(v[m & hit])
                    speeds[f"{name}_miss"] += list(v[m & ~hit])
    out = dict(slide_on_gt_contact={k: dict(n=len(v), mean_cm_s=float(np.mean(v))) for k, v in speeds.items()},
               pelvis_path_rmse_cm={k: dict(mean=float(np.mean(v)), median=float(np.median(v))) for k, v in path.items()})
    json.dump(out, open(RESULTS_DIR / "capture" / "foot_slide_diag.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="aist", choices=list(SETS))
    ap.add_argument("--diagnose", action="store_true", help="사후 진단만 → results/capture/foot_slide_diag.json")
    a = ap.parse_args()
    diagnose() if a.diagnose else run(a.set)
