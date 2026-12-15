"""
[85단계] 긴 영상에서 골반 수평 경로가 흘러가는 정도를 잰다 (docs/mocap/mocap_drift.md)

stage0: 지금 파이프라인(mocap/postprocess.solve, 규칙 ce, C1F1)의 골반 경로 오차를 단계마다 잰다. GPU 필요 없음.
  세트: AIST++ 처음 30(aist), 새 30(aist_new), 점프 20(aist_jump). 30초 넘는 8개는 docs/mocap/mocap_shared_shape.md 목록.
  단계: raw (GEM-X 세계 좌표 그대로), ce (높이 복원 뒤, 수평은 raw와 같음), c1f1 (디딘 발 고정 뒤 = 지금 결과)
  지표 (골반 = 엉덩이 둘 가운데, 수평 x·z, 평가 프레임은 s81.evaluate와 같음)
    (가) traj_rmse     전체를 회전·이동으로 한 번 맞춘 RMSE (s36.rigid2d_rmse) [cm]
    (나) drift         처음 5초 프레임만으로 회전·이동을 맞추고 전체에 적용한 오차. 10·20·30초 시점(앞뒤 0.5초 평균)과 끝(마지막 1초 평균) [cm]
    depth_rmse, lateral_rmse  (가)의 남은 오차를 정답 카메라 광축의 수평 방향(깊이)과 그에 수직인 방향(옆)으로 나눈 RMSE [cm]
출력: results/capture/mocap_drift.json (stage0 항목)
사용: python s85_drift_eval.py stage0
p6: P6 (11절) 흡수 상한 조정과 새 AIST++ 30 판정. python s85_drift_eval.py p6 --work C:/3DMoCap/cam_work [--gemx-mads <MADS 폴더>]
p5: P5 (10절) τ·blend 조정과 판정. python s85_drift_eval.py p5 --work C:/3DMoCap/cam_work --gemx-taichi <태극권 GEM-X 폴더>
p4: P4 (9절) ε 조정과 판정. python s85_drift_eval.py p4 --work C:/3DMoCap/cam_work --gemx-taichi <태극권 GEM-X 폴더>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import s17_gt_eval as ev
import s22_hybrid as hy
import s70_foot_contact as fc
from common import DATA_DIR, RESULTS_DIR

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mocap"))
import postprocess  # noqa: E402

SETS = dict(aist=("aist_keypoints", "aist_gt", "aist"), aist_new=("aist_keypoints_new", "aist_gt_new", "aist_new"),
            aist_jump=("aist_keypoints_jump", "aist_gt_jump", "aist_jump"), aist_fresh=("aist_keypoints_fresh", "aist_gt_fresh", "aist_fresh"))
LONG = {"aist": ["gBR_sFM_c01_d04_mBR0_ch01"],
        "aist_new": ["gBR_sFM_c01_d04_mBR1_ch02", "gBR_sFM_c01_d06_mBR4_ch20", "gHO_sFM_c01_d19_mHO0_ch01", "gKR_sFM_c01_d28_mKR0_ch01"],
        "aist_jump": ["gBR_sFM_c01_d06_mBR4_ch18", "gKR_sFM_c01_d30_mKR4_ch19", "gWA_sFM_c01_d26_mWA4_ch12"]}
FIT_SEC, MARKS = 5.0, (10.0, 20.0, 30.0)


def dirs(set_name):
    kp, gt, out = SETS[set_name]
    return DATA_DIR / kp / "fps30", DATA_DIR / gt, DATA_DIR / "gemx_out" / out


def rigid2d_fit(P, Q):
    """P를 Q에 맞추는 2D 회전 R(뒤집기 없음)과 이동 t: P @ R + t ≈ Q"""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    R = U @ np.diag([1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, mq - mp @ R


def frames_of(seq, set_name, z):
    """s81.evaluate와 같은 프레임 맞추기"""
    kp, gt, _ = dirs(set_name)
    d = ev.load_sequence(seq, kp, gt)
    frames = d["frames"]
    t = np.arange(frames.min(), frames.max() + 1)
    gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
    keep = gi < len(d["gt"])
    pos = np.clip(np.searchsorted(z["src_frames"], d["src_frames"][t]), 0, len(z["src_frames"]) - 1)
    assert (z["src_frames"][pos] == d["src_frames"][t]).all(), f"{seq}: GEM-X 프레임이 빠져 있음"
    det = np.isin(t, frames)[keep]
    time = (d["src_frames"][t][keep] - d["src_frames"][t][keep][0]) / d["src_fps"]
    return d, gi, keep, pos, det, time


def path_metrics(est, gt, det, time, depth_dir):
    """est, gt: (N,2) 골반 수평 경로 [m] (평가 범위 전체), det: 평가 프레임"""
    P, Q, tm = est[det], gt[det], time[det]
    out = dict(traj_rmse=ev_rmse(P, Q) * 100, duration_s=float(tm[-1] - tm[0]))
    R, t = rigid2d_fit(P, Q)
    res = P @ R + t - Q
    dd = depth_dir / np.linalg.norm(depth_dir)
    lat = np.array([-dd[1], dd[0]])
    out["depth_rmse"] = float(np.sqrt(np.mean((res @ dd) ** 2)) * 100)
    out["lateral_rmse"] = float(np.sqrt(np.mean((res @ lat) ** 2)) * 100)
    first = tm < tm[0] + FIT_SEC
    R5, t5 = rigid2d_fit(P[first], Q[first])
    e = np.linalg.norm(P @ R5 + t5 - Q, axis=1) * 100
    for m in MARKS:
        w = np.abs(tm - (tm[0] + m)) <= 0.5
        out[f"drift_{int(m)}s"] = float(e[w].mean()) if w.any() and tm[-1] - tm[0] >= m else None
    out["drift_end"] = float(e[tm >= tm[-1] - 1.0].mean())
    out["drift_curve"] = dict(t=(tm - tm[0])[::15].round(2).tolist(), err_cm=e[::15].round(1).tolist())
    return out


def ev_rmse(P, Q):
    import s36_foot_slide as s36
    return s36.rigid2d_rmse(P, Q)


def stage0_seq(set_name, seq):
    import s81_camera_eval as s81
    kp, gt, src = dirs(set_name)
    s81.KP_DIR, s81.GT_DIR = kp, gt
    name = seq.replace("_cAll_", "_c01_")
    npz = src / f"{name}.npz"
    zz = np.load(npz, allow_pickle=True)
    z = dict(zz)
    z["_seq"] = seq
    d, gi, keep, pos, det, time = frames_of(seq, set_name, z)
    s = postprocess.solve(zz, s81.mp_input(z, None), "c1")
    g = d["gt"][gi[keep]] / 100.0
    gt_path = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
    depth = d["R"][2, [0, 2]]                                              # 정답 카메라 광축(세계)의 수평 성분
    out = dict(frames=int(len(z["src_frames"])), n_eval=int(det.sum()))
    for tag, Wx in (("raw", s["raw"]), ("ce", s["base"]), ("c1f1", s["world"])):
        est = Wx[pos][keep][:, list(hy.HIPS)].mean(1)[:, [0, 2]]
        out[tag] = path_metrics(est, gt_path, det, time, depth)
    return out


TAUS = [0.5, 1, 2, 3, 5, 10, 20]
EPS = [0.0, 0.1, 0.25, 0.5, 1.0]                 # P4 ε 후보 (docs/mocap/mocap_drift.md 9절)


def vkey(p, tau, eps=None, contact="c1", c3p=None, blend=None, omax="default"):
    k = f"{p}@{tau}" if eps is None else f"{p}@{tau}@{eps}"
    k = k if blend is None else f"{k}~{blend}"
    k = k if omax == "default" else f"{k}^{omax}"
    return k if contact == "c1" else f"{k}#{contact}@{c3p}"


class NpzDict(dict):
    """np.load 결과처럼 .files 가 있는 dict"""
    files = property(lambda self: list(self))


def with_contact(zz, set_name, name):
    """GEM-X npz 에 접촉 로짓이 없으면 data/gemx_contact/<세트>/<이름>.npz (s70_gemx_contact) 에서 src_frames 가 같을 때만 붙인다"""
    if "static_conf_logits" in zz.files:
        return zz
    cp = DATA_DIR / "gemx_contact" / set_name / f"{name}.npz"
    if not cp.exists():
        return zz
    c = np.load(cp, allow_pickle=True)
    if not np.array_equal(np.asarray(c["src_frames"]), np.asarray(zz["src_frames"])):
        return zz
    return NpzDict({k: zz[k] for k in zz.files}, static_conf_logits=c["static_conf_logits"])
BG_DIR = {"aist": "tune_static", "aist_new": "judge_static", "aist_jump": "jump_static", "aist_fresh": "fresh_static"}
KEYS = ["traj_rmse", "depth_rmse", "lateral_rmse", "drift_10s", "drift_20s", "drift_30s", "drift_end", "foot_slide", "height_rmse", "mpjpe"]


def eval_seq(set_name, seq, variants, work):
    """AIST++ 시퀀스 하나에서 경로 변형들 [(p, τ)] → {"p@τ": 지표}. 고정 판정은 <work>/bg/<세트>/<이름>.npz (s83)"""
    import s81_camera_eval as s81
    kp, gt, src = dirs(set_name)
    s81.KP_DIR, s81.GT_DIR = kp, gt
    name = seq.replace("_cAll_", "_c01_")
    zz = with_contact(np.load(src / f"{name}.npz", allow_pickle=True), set_name, name)
    z = dict(zz)
    z["_seq"] = seq
    bgp = Path(work) / "bg" / BG_DIR[set_name] / f"{name}.npz"
    bg = dict(np.load(bgp, allow_pickle=True)) if bgp.exists() else None
    d, gi, keep, pos, det, time = frames_of(seq, set_name, z)
    mp = s81.mp_input(z, None)
    g = d["gt"][gi[keep]] / 100.0
    gt_path = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
    depth = d["R"][2, [0, 2]]
    sig = ev.gt_signals(d)
    gt_c = hy.gt_foot_contact(d["gt"])[gi[keep]]
    consecutive = det.copy()
    consecutive[1:] &= det[:-1]
    fps = d["fps"]
    g_cam = ev.centered((d["gt"][gi[keep]] @ d["R"].T + d["t"]) * np.array([1.0, -1.0, 1.0]) / 100.0)
    out = dict(has_bg=bg is not None)
    for v in variants:
        p, tau, eps, cm, c3p, blend, omax = tuple(v) + (None, None, None, "c1", None, None, "default")[len(v):]   # (경로, τ, ε, 디딤 판정, C3 문턱, blend, P6 상한)
        s = postprocess.solve(zz, mp, cm, bg=bg, path=p, path_tau=tau, path_eps=eps, c3_p=c3p, path_blend=blend, path_omax=omax)
        Wk = s["world"][pos][keep]
        est = Wk[:, list(hy.HIPS)].mean(1)[:, [0, 2]]
        r = path_metrics(est, gt_path, det, time, depth)
        r["foot_slide"] = hy.foot_slide(Wk[:, hy.ANKLES], gt_c, consecutive, fps)
        r["height_rmse"] = ev.height_metrics(Wk[:, hy.HIPS, 1].mean(1), sig["pelvis_h"][gi[keep]], det, [])["height_rmse"]
        C = postprocess_cam(zz)[pos][keep]
        R = hy.world_to_cam_rot(s["world"][pos][keep], C)
        pq = ev.centered(hy.to_npz_frame(Wk, R)[:, ev.COCO2MP])
        r["mpjpe"] = float(np.linalg.norm(pq[:, ev.BODY] - g_cam[:, ev.BODY], axis=2).mean(1)[det].mean() * 1000)
        r.update(path_used=s["path"], path_static_ratio=s["path_static_ratio"], contact_ratio=float(s["contact"].mean()),
                 cnt=fc.counts(s["contact"][pos][keep], gt_c, det))
        if s.get("ik_resid") is not None:
            mo = np.abs(s["leg_offset"]).sum(2) > 0
            r["ik_miss_p99_cm"] = float(np.percentile(s["ik_resid"][mo], 99) * 100) if mo.any() else 0.0
        out[vkey(p, tau, eps, cm, c3p, blend, omax)] = r
    return out


def postprocess_cam(zz):
    from s28_gemx_to_mediapipe import soma_names_to_mp33
    return soma_names_to_mp33(zz["joints_incam"], zz["joint_names"], y_down=True).astype(np.float64)


def _job(args):
    set_name, seq, variants, work = args
    return set_name, seq, eval_seq(set_name, seq, variants, work)


def run_eval(jobs, n_proc):
    from concurrent.futures import ProcessPoolExecutor
    res = {}
    with ProcessPoolExecutor(n_proc) as ex:
        for set_name, seq, r in ex.map(_job, jobs):
            res.setdefault(set_name, {})[seq] = r
            k0 = [k for k in r if k.startswith("p0@")][0]
            print(f"[{set_name}] {seq}: " + " ".join(f"{k} {r[k]['traj_rmse']:.1f}cm/{(r[k]['foot_slide'] or float('nan')):.1f}"
                                                     for k in r if "@" in k and k in (k0,) + tuple(list(r)[1:5])), flush=True)
    return res


def col(rows, vkey, k):
    return {s: (r[vkey].get(k) if r[vkey].get(k) is not None else None) for s, r in rows.items()}


def summarize(rows, chosen):
    o = dict(n=len(rows), means={}, minus_p0={}, path_used={})
    for v, vk in chosen.items():
        o["means"][v] = {}
        for k in KEYS:
            vals = [x for x in col(rows, vk, k).values() if x is not None]
            o["means"][v][k] = float(np.mean(vals)) if vals else None
        o["path_used"][v] = {u: sum(1 for r in rows.values() if r[vk]["path_used"] == u) for u in ("p0", "p1", "p2", "p3", "p4", "p5", "p6")}
        if v != "p0":
            o["minus_p0"][v] = {k: ev.paired(col(rows, chosen["p0"], k), col(rows, vk, k)) for k in KEYS}
    return o


def tune_and_judge(work, n_proc):
    dst = RESULTS_DIR / "capture" / "mocap_drift.json"
    res = json.load(open(dst, encoding="utf-8")) if dst.exists() else {}
    tune_seqs = [s for s in seqs_of("aist")[0] if s.replace("_cAll_", "_c01_") not in LONG["aist"]]
    vlist = [("p0", None), ("p1", None), ("p3", None)] + [("p2", t) for t in TAUS]
    tr = run_eval([("aist", s, vlist, work) for s in tune_seqs], n_proc).get("aist", {})
    grid = {}
    for t in TAUS:
        d_slide = ev.paired(col(tr, "p0@None", "foot_slide"), col(tr, f"p2@{t}", "foot_slide"))
        grid[str(t)] = dict(traj=float(np.mean(list(col(tr, f"p2@{t}", "traj_rmse").values()))), slide_diff=d_slide["mean"])
    ok = [t for t in TAUS if grid[str(t)]["slide_diff"] <= 1.0]
    tau = min(ok, key=lambda t: grid[str(t)]["traj"]) if ok else min(TAUS, key=lambda t: grid[str(t)]["slide_diff"])
    chosen = {"p0": "p0@None", "p1": "p1@None", "p2": f"p2@{tau}", "p3": "p3@None"}
    res["tune"] = dict(n=len(tune_seqs), grid=grid, tau=tau, summary=summarize(tr, chosen),
                       per_seq={s: {v: {k: r[vk].get(k) for k in KEYS + ["path_used", "path_static_ratio"]} for v, vk in chosen.items()} for s, r in tr.items()})
    print("조정 τ", tau, grid, flush=True)
    vlist = [("p0", None), ("p1", None), ("p2", tau), ("p3", None)]
    jobs = [(st, s, vlist, work) for st in ("aist_new", "aist_jump") for s in seqs_of(st)[0]]
    jr = run_eval(jobs, n_proc)
    long7 = {s.replace("_c01_", "_cAll_"): None for st in ("aist_new", "aist_jump") for s in LONG[st]}
    groups = {"long7": {s: jr[st][s] for st in ("aist_new", "aist_jump") for s in jr.get(st, {}) if s in long7},
              "aist_new": jr.get("aist_new", {}), "aist_jump": jr.get("aist_jump", {})}
    res["judge"] = dict(tau=tau, summary={g: summarize(rows, chosen) for g, rows in groups.items()},
                        per_seq={st: {s: {v: {k: r[vk].get(k) for k in KEYS + ["path_used", "path_static_ratio"]} for v, vk in chosen.items()}
                                      for s, r in jr.get(st, {}).items()} for st in jr},
                        curves={s: {v: r[vk]["drift_curve"] for v, vk in chosen.items()} for s, r in groups["long7"].items()})
    json.dump(res, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    return res


def seqs_of(set_name):
    kp, gt, _ = dirs(set_name)
    seqs, excluded = [], {}
    for s in (gt / "subset.txt").read_text().split():
        if not (kp / f"{s}.npz").exists():
            excluded[s] = "MediaPipe 키포인트 없음"
        elif len(ev.load_sequence(s, kp, gt)["frames"]) < 30:
            excluded[s] = "MediaPipe 검출 30프레임 미만"
        else:
            seqs.append(s)
    return seqs, excluded


def mean_of(rows, tag, key):
    v = [r[tag][key] for r in rows if r[tag].get(key) is not None]
    return (float(np.mean(v)), len(v)) if v else (None, 0)


def stage0():
    res = dict(per_seq={}, excluded={}, summary={})
    for set_name in SETS:
        seqs, excl = seqs_of(set_name)
        res["excluded"][set_name] = excl
        res["per_seq"][set_name] = {}
        for s in seqs:
            r = stage0_seq(set_name, s)
            res["per_seq"][set_name][s] = r
            print(f"[{set_name}] {s}: {r['c1f1']['duration_s']:.0f}s 경로 raw {r['raw']['traj_rmse']:.1f} c1f1 {r['c1f1']['traj_rmse']:.1f}cm, "
                  f"끝 흐름 {r['c1f1']['drift_end']:.1f}cm", flush=True)
    groups = {k: [r for r in res["per_seq"][k].values()] for k in SETS}
    groups["long8"] = [res["per_seq"][k][s.replace("_c01_", "_cAll_")] for k in LONG for s in LONG[k]]
    keys = ["traj_rmse", "depth_rmse", "lateral_rmse", "drift_10s", "drift_20s", "drift_30s", "drift_end", "duration_s"]
    for g, rows in groups.items():
        res["summary"][g] = {tag: {k: dict(zip(("mean", "n"), mean_of(rows, tag, k))) for k in keys} for tag in ("raw", "ce", "c1f1")}
        res["summary"][g]["n"] = len(rows)
    res["long8"] = {k: LONG[k] for k in LONG}
    dst = RESULTS_DIR / "capture" / "mocap_drift.json"
    old = json.load(open(dst, encoding="utf-8")) if dst.exists() else {}
    old["stage0"] = res
    json.dump(old, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for g, o in res["summary"].items():
        print(g, o["n"], {tag: {k: (round(v["mean"], 1) if v["mean"] is not None else None) for k, v in o[tag].items()} for tag in ("raw", "c1f1")})


MADS_NAMES = [f"Kata_{s}" for s in ("F2", "F3", "F4", "N2", "N3", "P3")] + [f"Taichi_S{i}" for i in range(1, 7)]


def mads_mp(name, src_frames):
    """MADS MediaPipe(15fps)를 GEM-X 프레임(각 프레임을 두 번 쓴 30fps, 원래 프레임 = src // 2)에 맞춘다"""
    k = np.load(DATA_DIR / "mads_keypoints" / "C0" / f"{name}.npz", allow_pickle=True)
    im = np.asarray(k["image"], np.float64)
    idx = np.clip(np.asarray(src_frames, int) // 2, 0, len(im) - 1)
    det = np.zeros(len(im), bool)
    det[np.unique(k["data"][:, 0]).astype(int).clip(0, len(im) - 1)] = True
    return dict(img=im[idx][..., :2], vis=im[idx][..., 3], det=det[idx])


def mads_seq(name, gemx_npz, bg_npz, variants):
    """MADS 시퀀스 하나 (카메라 C0). 평가 프레임: s50.evaluate와 같이 MediaPipe 검출 & 정답 유효 & GEM-X 결과 있음"""
    import s50_mads_eval as s50
    from s28_gemx_to_mediapipe import soma_names_to_mp33
    g = np.load(DATA_DIR / "mads_gt" / f"{name}.npz")
    gt = s50.interp_nan(g["kp3d"].astype(np.float64))
    valid, R0, t0 = g["valid"], g["R"][0], g["t"][0]
    n, fps = len(gt), s50.FPS
    kpf = DATA_DIR / "mads_keypoints" / "C0" / f"{name}.npz"
    frames, _ = s50.pp.provided_load(kpf)
    t = np.arange(frames.min(), frames.max() + 1)
    t = t[t < n]
    det = np.isin(t, frames)
    zz = np.load(gemx_npz, allow_pickle=True)
    src = np.asarray(zz["src_frames"], int)
    even = src % 2 == 0
    kk = src[even] // 2
    has = np.zeros(n, bool)
    has[kk[kk < n]] = True
    m = det & valid[t] & has[t]
    pos = np.full(n, -1)
    pos[kk[kk < n]] = np.where(even)[0][kk < n]
    sig = s50.gt_signals(gt, fps)
    gt_c = s50.gt_foot_contact(gt, fps)[t] & m[:, None]
    consecutive = m.copy()
    consecutive[1:] &= m[:-1]
    consecutive[0] = False
    gt_path = gt[t][:, [11, 12]].mean(1)[:, [0, 2]] / 100.0
    g_cam = ev.centered((gt[t] @ R0.T + t0) * FLIP3 / 100.0)
    bg = dict(np.load(bg_npz, allow_pickle=True)) if bg_npz is not None and Path(bg_npz).exists() else None
    mp = mads_mp(name, src)
    Call = soma_names_to_mp33(zz["joints_incam"], zz["joint_names"], y_down=True).astype(np.float64)
    out = dict(has_bg=bg is not None, chunks=int(len(zz["chunk_starts"])) if "chunk_starts" in zz.files else 0)
    pt = np.where(pos[t] >= 0, pos[t], 0)
    for v in variants:
        p, tau, eps, cm, c3p, blend, omax = tuple(v) + (None, None, None, "c1", None, None, "default")[len(v):]   # (경로, τ, ε, 디딤 판정, C3 문턱, blend, P6 상한)
        s = postprocess.solve(zz, mp, cm, bg=bg, path=p, path_tau=tau, path_eps=eps, c3_p=c3p, path_blend=blend, path_omax=omax)
        Wk = s["world"][pt]
        est = Wk[:, list(hy.HIPS)].mean(1)[:, [0, 2]]
        r = path_metrics(est, gt_path, m, t / fps, R0[2, [0, 2]])
        r["foot_slide"] = hy.foot_slide(Wk[:, hy.ANKLES], gt_c, consecutive, fps)
        r["height_rmse"] = ev.height_metrics(Wk[:, hy.HIPS, 1].mean(1), sig["pelvis_h"][t], m, [])["height_rmse"]
        R = hy.world_to_cam_rot(Wk, Call[pt])
        pq = ev.centered(hy.to_npz_frame(Wk, R)[:, ev.COCO2MP])
        r["mpjpe"] = float(np.linalg.norm(pq[:, ev.BODY] - g_cam[:, ev.BODY], axis=2).mean(1)[m].mean() * 1000)
        r.update(path_used=s["path"], path_static_ratio=s["path_static_ratio"], cnt=fc.counts(s["contact"][pt], gt_c, m))
        if s.get("ik_resid") is not None:
            mo = np.abs(s["leg_offset"]).sum(2) > 0
            r["ik_miss_p99_cm"] = float(np.percentile(s["ik_resid"][mo], 99) * 100) if mo.any() else 0.0
        out[vkey(p, tau, eps, cm, c3p, blend, omax)] = r
    return out


FLIP3 = np.array([1.0, -1.0, 1.0])


def _mads_job(args):
    name, gx, bgp, variants = args
    return name, mads_seq(name, gx, bgp, variants)


def judge_mads(work, gemx_taichi, n_proc):
    """MADS 12: 가라테는 data/gemx_out/mads/C0, 태극권은 지금 설정으로 다시 돌린 <gemx_taichi>/<이름>_C0.npz.
    고정 판정 배경 움직임: <work>/bg/mads/<이름>_C0.npz"""
    from concurrent.futures import ProcessPoolExecutor
    dst = RESULTS_DIR / "capture" / "mocap_drift.json"
    res = json.load(open(dst, encoding="utf-8"))
    tau = res["tune"]["tau"]
    vlist = [("p0", None), ("p1", None), ("p2", tau), ("p3", None)]
    jobs = []
    for nm in MADS_NAMES:
        gx = (Path(gemx_taichi) if nm.startswith("Taichi") else DATA_DIR / "gemx_out" / "mads" / "C0") / f"{nm}_C0.npz"
        jobs.append((nm, gx, Path(work) / "bg" / "mads" / f"{nm}_C0.npz", vlist))
    rows = {}
    with ProcessPoolExecutor(n_proc) as ex:
        for nm, r in ex.map(_mads_job, jobs):
            rows[nm] = r
            print(f"[mads] {nm}: " + " ".join(f"{k} {r[k]['traj_rmse']:.1f}cm" for k in r if "@" in k), flush=True)
    chosen = {"p0": "p0@None", "p1": "p1@None", "p2": f"p2@{tau}", "p3": "p3@None"}
    res["judge"]["summary"]["mads"] = summarize(rows, chosen)
    res["judge"]["per_seq"]["mads"] = {s: {v: {k: r[vk].get(k) for k in KEYS + ["path_used", "path_static_ratio"]} for v, vk in chosen.items()}
                                       for s, r in rows.items()}
    res["judge"]["mads_chunks"] = {s: r["chunks"] for s, r in rows.items()}
    json.dump(res, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def p4_tune_and_judge(work, gemx_taichi, n_proc):
    """P4 (docs/mocap/mocap_drift.md 9절): τ 는 P2 에서 고른 값 그대로, ε 를 조정 세트에서 고른 뒤 판정 세트(긴 7, 새 30, 점프 20, MADS 12)에서 P0 와 비교.
    결과는 mocap_drift.json 의 p4 항목 (P1~P3 결과는 건드리지 않는다)"""
    from concurrent.futures import ProcessPoolExecutor
    dst = RESULTS_DIR / "capture" / "mocap_drift.json"
    res = json.load(open(dst, encoding="utf-8"))
    tau = res["tune"]["tau"]
    tune_seqs = [s for s in seqs_of("aist")[0] if s.replace("_cAll_", "_c01_") not in LONG["aist"]]
    vlist = [("p0", None)] + [("p4", tau, e) for e in EPS]
    tr = run_eval([("aist", s, vlist, work) for s in tune_seqs], n_proc).get("aist", {})
    grid = {}
    for e in EPS:
        k = vkey("p4", tau, e)
        grid[str(e)] = dict(traj=float(np.mean(list(col(tr, k, "traj_rmse").values()))),
                            slide_diff=ev.paired(col(tr, "p0@None", "foot_slide"), col(tr, k, "foot_slide"))["mean"])
    ok = [e for e in EPS if grid[str(e)]["slide_diff"] <= 0.5]
    if ok:
        best = min(grid[str(e)]["traj"] for e in ok)
        eps = min(e for e in ok if grid[str(e)]["traj"] <= best + 0.1)        # 0.1cm 안이면 작은 ε (덜 미끄러짐)
    else:
        eps = min(EPS, key=lambda e: grid[str(e)]["slide_diff"])
    chosen = {"p0": "p0@None", "p4": vkey("p4", tau, eps)}
    out = dict(tau=tau, eps=eps, tune=dict(n=len(tune_seqs), grid=grid, summary=summarize(tr, chosen)))
    print("조정 ε", eps, grid, flush=True)
    vlist = [("p0", None), ("p4", tau, eps)]
    jr = run_eval([(st, s, vlist, work) for st in ("aist_new", "aist_jump") for s in seqs_of(st)[0]], n_proc)
    long7 = {s.replace("_c01_", "_cAll_") for st in ("aist_new", "aist_jump") for s in LONG[st]}
    groups = {"long7": {s: jr[st][s] for st in ("aist_new", "aist_jump") for s in jr.get(st, {}) if s in long7},
              "aist_new": jr.get("aist_new", {}), "aist_jump": jr.get("aist_jump", {})}
    jobs = []
    for nm in MADS_NAMES:
        gx = (Path(gemx_taichi) if nm.startswith("Taichi") else DATA_DIR / "gemx_out" / "mads" / "C0") / f"{nm}_C0.npz"
        jobs.append((nm, gx, Path(work) / "bg" / "mads" / f"{nm}_C0.npz", vlist))
    with ProcessPoolExecutor(n_proc) as ex:
        groups["mads"] = dict(ex.map(_mads_job, jobs))
    out["judge"] = dict(summary={g: summarize(rows, chosen) for g, rows in groups.items()},
                        per_seq={g: {s: {v: {k: r[vk].get(k) for k in KEYS + ["path_used", "path_static_ratio"]} for v, vk in chosen.items()}
                                     for s, r in rows.items()} for g, rows in groups.items()},
                        curves={s: {v: r[vk]["drift_curve"] for v, vk in chosen.items()} for s, r in groups["long7"].items()})
    res["p4"] = out
    res["p4"]["verdict"] = verdict({"judge": out["judge"]}, variants=("p4",))["p4"]
    json.dump(res, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(res["p4"]["verdict"], ensure_ascii=False, indent=1))
    return out


P5_TAUS, P5_BLENDS = [1.0, 2.0, 5.0], [0.1, 0.2, 0.4]


def p5_tune_and_judge(work, gemx_taichi, n_proc):
    """P5 (docs/mocap/mocap_drift.md 10절): τ·blend 를 조정 세트에서 고르고 판정 세트(긴 7, 새 30, 점프 20, MADS 12)에서 P0 와 비교.
    결과는 mocap_drift.json 의 p5 항목 (다른 항목은 건드리지 않는다)"""
    from concurrent.futures import ProcessPoolExecutor
    dst = RESULTS_DIR / "capture" / "mocap_drift.json"
    res = json.load(open(dst, encoding="utf-8"))
    tune_seqs = [s for s in seqs_of("aist")[0] if s.replace("_cAll_", "_c01_") not in LONG["aist"]]
    cands = [(t, b) for t in P5_TAUS for b in P5_BLENDS]
    vlist = [("p0", None)] + [("p5", t, None, "c1", None, b) for t, b in cands]
    tr = run_eval([("aist", s, vlist, work) for s in tune_seqs], n_proc).get("aist", {})
    grid = {}
    for t, b in cands:
        k = vkey("p5", t, None, "c1", None, b)
        grid[f"{t}~{b}"] = dict(tau=t, blend=b, traj=float(np.mean(list(col(tr, k, "traj_rmse").values()))),
                                slide_diff=ev.paired(col(tr, "p0@None", "foot_slide"), col(tr, k, "foot_slide"))["mean"],
                                mpjpe_diff=ev.paired(col(tr, "p0@None", "mpjpe"), col(tr, k, "mpjpe"))["mean"])
    ok = [g for g in grid.values() if g["slide_diff"] <= 0.5 and g["mpjpe_diff"] <= 2.0]
    if ok:
        best = min(g["traj"] for g in ok)
        near = [g for g in ok if g["traj"] <= best + 0.1]
        pick = sorted(near, key=lambda g: (-g["tau"], g["blend"]))[0]          # 0.1cm 안이면 큰 τ, 그다음 작은 blend
    else:
        pick = min(grid.values(), key=lambda g: (g["slide_diff"], g["mpjpe_diff"]))
    tau, blend = pick["tau"], pick["blend"]
    chosen = {"p0": "p0@None", "p5": vkey("p5", tau, None, "c1", None, blend)}
    out = dict(tau=tau, blend=blend, tune=dict(n=len(tune_seqs), grid=grid, summary=summarize(tr, chosen)))
    print("조정 τ, blend", tau, blend, json.dumps(grid, ensure_ascii=False), flush=True)
    vlist = [("p0", None), ("p5", tau, None, "c1", None, blend)]
    jr = run_eval([(st, s, vlist, work) for st in ("aist_new", "aist_jump") for s in seqs_of(st)[0]], n_proc)
    long7 = {s.replace("_c01_", "_cAll_") for st in ("aist_new", "aist_jump") for s in LONG[st]}
    groups = {"long7": {s: jr[st][s] for st in ("aist_new", "aist_jump") for s in jr.get(st, {}) if s in long7},
              "aist_new": jr.get("aist_new", {}), "aist_jump": jr.get("aist_jump", {})}
    jobs = []
    for nm in MADS_NAMES:
        gx = (Path(gemx_taichi) if nm.startswith("Taichi") else DATA_DIR / "gemx_out" / "mads" / "C0") / f"{nm}_C0.npz"
        jobs.append((nm, gx, Path(work) / "bg" / "mads" / f"{nm}_C0.npz", vlist))
    with ProcessPoolExecutor(n_proc) as ex:
        groups["mads"] = dict(ex.map(_mads_job, jobs))
    keys = KEYS + ["path_used", "path_static_ratio", "ik_miss_p99_cm"]
    out["judge"] = dict(summary={g: summarize(rows, chosen) for g, rows in groups.items()},
                        per_seq={g: {s: {v: {k: r[vk].get(k) for k in keys} for v, vk in chosen.items()} for s, r in rows.items()}
                                 for g, rows in groups.items()},
                        curves={s: {v: r[vk]["drift_curve"] for v, vk in chosen.items()} for s, r in groups["long7"].items()},
                        ik_miss_p99_cm={g: float(np.mean([r[chosen["p5"]].get("ik_miss_p99_cm") or 0.0 for r in rows.values()]))
                                        for g, rows in groups.items()})
    out["verdict"] = verdict_p5(out["judge"]["summary"])
    res["p5"] = out
    json.dump(res, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out["verdict"], ensure_ascii=False, indent=1))
    return out


P6_OMAX = [0.03, 0.05, 0.1, 0.2, None]


def _contact_pooled(rows, vk):
    c = {q: sum(r[vk]["cnt"][q] for r in rows.values()) for q in ("tp", "n_pred", "n_gt", "n")}
    return fc.prf(c)


def _seq_rate(rows, vk, num, den):
    return {s: (r[vk]["cnt"][num] / r[vk]["cnt"][den] if r[vk]["cnt"][den] else None) for s, r in rows.items()}


def p6_tune_and_judge(work, gemx_mads, n_proc):
    """P6 (docs/mocap/mocap_drift.md 11절): 흡수 상한 omax 를 조정 세트(C3)에서 고르고, 새 AIST++ 30(aist_fresh)에서
    지금 기본(P0 + C1)과 P6 + C3 를 비교한다. P0 + C3, P6 + C1 은 나눠 보기용, MADS 12 는 참고. 결과는 mocap_drift.json 의 p6 항목"""
    from concurrent.futures import ProcessPoolExecutor
    dst = RESULTS_DIR / "capture" / "mocap_drift.json"
    res = json.load(open(dst, encoding="utf-8"))
    tau, blend, c3p = res["p5"]["tau"], res["p5"]["blend"], postprocess.C3_P
    tune_seqs = [s for s in seqs_of("aist")[0] if s.replace("_cAll_", "_c01_") not in LONG["aist"]]
    base = ("p0", None, None, "c3", c3p)
    vlist = [base] + [("p6", tau, None, "c3", c3p, blend, o) for o in P6_OMAX]
    tr = run_eval([("aist", s, vlist, work) for s in tune_seqs], n_proc).get("aist", {})
    kb = vkey(*base)
    grid = {}
    for o in P6_OMAX:
        k = vkey("p6", tau, None, "c3", c3p, blend, o)
        grid[str(o)] = dict(omax=o, traj=float(np.mean(list(col(tr, k, "traj_rmse").values()))),
                            slide_diff=ev.paired(col(tr, kb, "foot_slide"), col(tr, k, "foot_slide"))["mean"],
                            mpjpe_diff=ev.paired(col(tr, kb, "mpjpe"), col(tr, k, "mpjpe"))["mean"])
    ok = [g for g in grid.values() if g["slide_diff"] <= 0.5 and g["mpjpe_diff"] <= 1.0]
    if ok:
        best = min(g["traj"] for g in ok)
        near = [g for g in ok if g["traj"] <= best + 0.1]
        pick = sorted(near, key=lambda g: (float("inf") if g["omax"] is None else g["omax"]))[0]   # 0.1cm 안이면 작은 상한
    else:
        pick = min(grid.values(), key=lambda g: g["mpjpe_diff"])
    omax = pick["omax"]
    out = dict(tau=tau, blend=blend, c3_p=c3p, omax=omax, tune=dict(n=len(tune_seqs), grid=grid))
    print("조정 omax", omax, json.dumps(grid, ensure_ascii=False), flush=True)
    V = {"p0c1": ("p0", None), "p0c3": ("p0", None, None, "c3", c3p),
         "p6c1": ("p6", tau, None, "c1", None, blend, omax), "p6c3": ("p6", tau, None, "c3", c3p, blend, omax)}
    seqs, excluded = seqs_of("aist_fresh")
    jr = run_eval([("aist_fresh", s, list(V.values()), work) for s in seqs], n_proc).get("aist_fresh", {})
    chosen = {k: vkey(*v) for k, v in V.items()}
    keys = KEYS + ["path_used", "path_static_ratio", "ik_miss_p99_cm"]
    J = {}
    for v in ("p0c3", "p6c1", "p6c3"):
        J[v] = {k: ev.paired(col(jr, chosen["p0c1"], k), col(jr, chosen[v], k)) for k in KEYS}
        J[v]["recall"] = ev.paired(_seq_rate(jr, chosen["p0c1"], "tp", "n_gt"), _seq_rate(jr, chosen[v], "tp", "n_gt"))
    means = {v: {k: float(np.mean([x for x in col(jr, vk, k).values() if x is not None])) for k in KEYS} for v, vk in chosen.items()}
    pooled = {v: _contact_pooled(jr, vk) for v, vk in chosen.items()}
    path_used = {v: {u: sum(1 for r in jr.values() if r[vk]["path_used"] == u) for u in ("p0", "p6")} for v, vk in chosen.items()}
    ik = {v: float(np.mean([r[vk].get("ik_miss_p99_cm") or 0.0 for r in jr.values()])) for v, vk in chosen.items()}
    d = J["p6c3"]
    cond = dict(traj_upper=d["traj_rmse"]["ci"][1], drift_end_upper=d["drift_end"]["ci"][1], slide_upper=d["foot_slide"]["ci"][1],
                mpjpe_upper=d["mpjpe"]["ci"][1], height_upper=d["height_rmse"]["ci"][1], recall_lower=d["recall"]["ci"][0],
                precision_drop=pooled["p6c3"]["precision"] - pooled["p0c1"]["precision"])
    passed = (cond["traj_upper"] < 0 and cond["drift_end_upper"] < 0 and cond["slide_upper"] <= 1.0 and cond["mpjpe_upper"] <= 2.0
              and cond["height_upper"] <= 0.2 and cond["recall_lower"] > 0 and cond["precision_drop"] >= -0.05
              and path_used["p6c3"]["p6"] == len(jr))
    out["judge"] = dict(n=len(jr), excluded=excluded, means=means, pooled=pooled, minus_p0c1=J, path_used=path_used, ik_miss_p99_cm=ik,
                        conditions=cond, passed=bool(passed),
                        per_seq={s: {v: {k: r[vk].get(k) for k in keys} for v, vk in chosen.items()} for s, r in jr.items()},
                        curves={s: {v: r[vk]["drift_curve"] for v, vk in chosen.items() if v in ("p0c1", "p6c3")} for s, r in jr.items()})
    if gemx_mads:
        jobs = [(nm, Path(gemx_mads) / f"{nm}_C0.npz", Path(work) / "bg" / "mads" / f"{nm}_C0.npz", [V["p0c1"], V["p6c3"]]) for nm in MADS_NAMES]
        with ProcessPoolExecutor(n_proc) as ex:
            mr = dict(ex.map(_mads_job, jobs))
        out["mads_reference"] = {k: ev.paired(col(mr, chosen["p0c1"], k), col(mr, chosen["p6c3"], k)) for k in KEYS}
        out["mads_reference_means"] = {v: {k: float(np.mean([r[chosen[v]][k] for r in mr.values() if r[chosen[v]].get(k) is not None]))
                                           for k in KEYS} for v in ("p0c1", "p6c3")}
    res["p6"] = out
    json.dump(res, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(dict(conditions=cond, passed=bool(passed)), ensure_ascii=False, indent=1))
    return out


def verdict_p5(J):
    """10.4절: 5절 기준과 같되 MPJPE 는 다리를 바꾸므로 '같음' 대신 구간 상한 ≤ +2mm"""
    c = {}
    for g in ("long7", "mads", "aist_new", "aist_jump"):
        d = J[g]["minus_p0"]["p5"]
        c[f"{g}_traj_upper"] = d["traj_rmse"]["ci"][1]
        c[f"{g}_slide_upper"] = d["foot_slide"]["ci"][1]
        c[f"{g}_height_upper"] = d["height_rmse"]["ci"][1]
        c[f"{g}_mpjpe_upper"] = d["mpjpe"]["ci"][1]
    ok = c["long7_traj_upper"] < 0 and c["mads_traj_upper"] < 0 and c["aist_new_traj_upper"] <= 1.0 and c["aist_jump_traj_upper"] <= 1.0
    ok &= all(c[k] <= 1.0 for k in c if k.endswith("_slide_upper")) and all(c[k] <= 0.2 for k in c if k.endswith("_height_upper"))
    ok &= all(c[k] <= 2.0 for k in c if k.endswith("_mpjpe_upper"))
    return dict(conditions=c, passed=bool(ok))


def verdict(res, variants=("p1", "p2", "p3")):
    J = res["judge"]["summary"]
    out = {}
    for v in variants:
        c = {}
        for g in ("long7", "mads"):
            if g in J:
                c[f"{g}_traj_upper"] = J[g]["minus_p0"][v]["traj_rmse"]["ci"][1]
        for g in ("aist_new", "aist_jump"):
            c[f"{g}_traj_upper"] = J[g]["minus_p0"][v]["traj_rmse"]["ci"][1]
        for g in [x for x in ("long7", "aist_new", "aist_jump", "mads") if x in J]:
            d = J[g]["minus_p0"][v]
            c[f"{g}_slide_upper"] = d["foot_slide"]["ci"][1]
            c[f"{g}_height_upper"] = d["height_rmse"]["ci"][1]
            c[f"{g}_mpjpe_mean"] = d["mpjpe"]["mean"]
        ok = all(c.get(f"{g}_traj_upper", -1) < 0 for g in ("long7", "mads")) and all(c[f"{g}_traj_upper"] <= 1.0 for g in ("aist_new", "aist_jump"))
        ok &= all(c[k] <= 1.0 for k in c if k.endswith("_slide_upper")) and all(c[k] <= 0.2 for k in c if k.endswith("_height_upper"))
        ok &= all(abs(c[k]) < 0.01 for k in c if k.endswith("_mpjpe_mean"))
        out[v] = dict(conditions=c, passed=bool(ok and "mads" in J), long7_traj=J["long7"]["means"][v]["traj_rmse"])
    passed = [v for v in variants if out[v]["passed"]]
    out["chosen"] = min(passed, key=lambda v: out[v]["long7_traj"]) if passed else None
    out["mads_included"] = "mads" in J
    res["verdict"] = out
    return out


def bg_shift_filtered(npz):
    """s70.static_from_bg 와 같은 배경 이동 값 (5프레임 중앙값 필터 뒤, 못 잰 프레임 제외)"""
    from scipy.ndimage import median_filter
    b = np.load(npz, allow_pickle=True)
    ok, sh = b["bg_ok"].astype(bool), b["bg_shift_pct"].astype(np.float64)
    if ok.sum() == 0:
        return np.zeros(0)
    idx = np.arange(len(sh))
    s = median_filter(np.interp(idx, idx[ok], sh[ok]), size=5, mode="nearest")
    return s[ok]


def gate_thr(work):
    """docs/mocap/mocap_drift.md 7.1: AIST++ 처음 30 원본 배경 이동(필터 뒤) 99백분위 × 3"""
    files = sorted((Path(work) / "bg" / "tune_static").glob("*.npz"))
    allv = np.concatenate([bg_shift_filtered(f) for f in files])
    p99 = float(np.percentile(allv, 99))
    return dict(n_seq=len(files), n_frames=int(len(allv)), p99=p99, thr=3 * p99)


def gate_ref(work, thr):
    """참고: 작업 1 팬·줌 영상(조정·판정)과 고정 원본에서 고정 프레임 비율이 PATH_MIN_STATIC 미만이라 P0 로 돌아가는 비율.
    배경을 못 잰 프레임은 빼고 센다(모든 영상에서 99.8% 이상 잼)"""
    out = {}
    for g in ("tune_static", "judge_static", "jump_static", "tune_pan", "tune_zoom", "judge_pan", "judge_zoom"):
        files = sorted((Path(work) / "bg" / g).glob("*.npz"))
        if not files:
            continue
        ratios = {f.stem: float((bg_shift_filtered(f) < thr).mean()) for f in files}
        out[g] = dict(n=len(files), to_p0=int(sum(r < postprocess.PATH_MIN_STATIC for r in ratios.values())),
                      ratio_median=float(np.median(list(ratios.values()))), per_seq=ratios)
    return out


def figure(res, seq=None):
    """긴 7 중 하나의 위에서 본 골반 경로: 정답, P0, 고른 변형 (없으면 긴 7 (가)가 가장 낮은 변형). 다시 계산해서 그린다"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import s81_camera_eval as s81
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    ch = res.get("verdict", {}).get("chosen")
    J = res["judge"]
    best = ch or min(("p1", "p2", "p3"), key=lambda v: J["summary"]["long7"]["means"][v]["traj_rmse"])
    tau = J["tau"] if best == "p2" else None
    if seq is None:
        rows = {s: r for st in ("aist_new", "aist_jump") for s, r in J["per_seq"][st].items() if s in J["curves"]}
        seq = sorted(rows, key=lambda s: rows[s]["p0"]["traj_rmse"])[len(rows) // 2]   # P0 (가)가 가운데인 것 (고르는 데 결과 차이를 안 씀)
    st = "aist_new" if seq in J["per_seq"]["aist_new"] else "aist_jump"
    kp, gt, src = dirs(st)
    s81.KP_DIR, s81.GT_DIR = kp, gt
    name = seq.replace("_cAll_", "_c01_")
    zz = np.load(src / f"{name}.npz", allow_pickle=True)
    z = dict(zz)
    z["_seq"] = seq
    bg = dict(np.load(Path(FIG_WORK) / "bg" / BG_DIR[st] / f"{name}.npz", allow_pickle=True))
    d, gi, keep, pos, det, time = frames_of(seq, st, z)
    mp = s81.mp_input(z, None)
    g = d["gt"][gi[keep]] / 100.0
    gt_path = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    ax = axes[0]
    ax.plot(gt_path[det, 0] * 100, gt_path[det, 1] * 100, color="k", lw=1.6, label="정답")
    cols = {"p0": "#d62728", "p1": "#9467bd", "p2": "#2ca02c", "p3": "#1f77b4"}
    shown = ("p0", best) if ch else ("p0", "p2", "p3")                     # 고른 변형이 없으면 P2, P3 를 같이 그림
    for v in shown:
        tau = J["tau"] if v == "p2" else None
        s = postprocess.solve(zz, mp, "c1", bg=bg, path=v, path_tau=tau)
        est = s["world"][pos][keep][:, list(hy.HIPS)].mean(1)[:, [0, 2]]
        P, Q = est[det], gt_path[det]
        Rm, t = rigid2d_fit(P, Q)
        A = P @ Rm + t
        ax.plot(A[:, 0] * 100, A[:, 1] * 100, color=cols[v], lw=1.0,
                label=f"{v.upper()}{(' τ=' + str(tau) + '초') if tau else ''} (가) {J['per_seq'][st][seq][v]['traj_rmse']:.1f}cm")
    ax.set_aspect("equal")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("z [cm]")
    ax.set_title(f"위에서 본 골반 경로 (전체를 회전·이동으로 맞춤)\n{seq}")
    ax.legend(fontsize=8)
    ax = axes[1]
    for v, c in (("p0", "#d62728"), ("p1", "#9467bd"), ("p2", "#2ca02c"), ("p3", "#1f77b4")):
        m = [J["summary"]["long7"]["means"][v][k] for k in ("drift_10s", "drift_20s", "drift_30s", "drift_end")]
        ax.plot(range(4), m, marker="o", color=c, label=v.upper())
    ax.set_xticks(range(4), ["10초", "20초", "30초", "끝"])
    ax.set_ylabel("처음 5초로 맞춘 뒤 오차 [cm]")
    ax.set_title("긴 7 평균 흐름 (나)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    dst = RESULTS_DIR / "figures" / "mocap_drift.png"
    fig.savefig(dst, dpi=130)
    print("그림", dst, seq)
    return seq


def figure_p5(res, seq=None):
    """P5 그림 (mocap_drift_p5.png): 긴 7 중 하나의 위에서 본 골반 경로(정답, P0, P5)와 긴 7 평균 흐름. 다시 계산해서 그린다"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import s81_camera_eval as s81
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    P5 = res["p5"]
    J, tau, blend = P5["judge"], P5["tau"], P5["blend"]
    if seq is None:
        rows = {s: r for st in ("aist_new", "aist_jump") for s, r in J["per_seq"][st].items() if s in J["curves"]}
        seq = sorted(rows, key=lambda s: rows[s]["p0"]["traj_rmse"])[len(rows) // 2]   # P0 (가)가 가운데인 것 (고르는 데 결과 차이를 안 씀)
    st = "aist_new" if seq in J["per_seq"]["aist_new"] else "aist_jump"
    kp, gt, src = dirs(st)
    s81.KP_DIR, s81.GT_DIR = kp, gt
    name = seq.replace("_cAll_", "_c01_")
    zz = np.load(src / f"{name}.npz", allow_pickle=True)
    z = dict(zz)
    z["_seq"] = seq
    bg = dict(np.load(Path(FIG_WORK) / "bg" / BG_DIR[st] / f"{name}.npz", allow_pickle=True))
    d, gi, keep, pos, det, time = frames_of(seq, st, z)
    mp = s81.mp_input(z, None)
    g = d["gt"][gi[keep]] / 100.0
    gt_path = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    ax = axes[0]
    ax.plot(gt_path[det, 0] * 100, gt_path[det, 1] * 100, color="k", lw=1.6, label="정답")
    for v, c in (("p0", "#d62728"), ("p5", "#2ca02c")):
        kw = dict(path_tau=tau, path_blend=blend) if v == "p5" else {}
        s = postprocess.solve(zz, mp, "c1", bg=bg, path=v, **kw)
        est = s["world"][pos][keep][:, list(hy.HIPS)].mean(1)[:, [0, 2]]
        P, Q = est[det], gt_path[det]
        Rm, t = rigid2d_fit(P, Q)
        A = P @ Rm + t
        lab = f"{v.upper()}{(' τ=' + str(tau) + '초 blend=' + str(blend) + '초') if v == 'p5' else ''} (가) {J['per_seq'][st][seq][v]['traj_rmse']:.1f}cm"
        ax.plot(A[:, 0] * 100, A[:, 1] * 100, color=c, lw=1.0, label=lab)
    ax.set_aspect("equal")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("z [cm]")
    ax.set_title(f"위에서 본 골반 경로 (전체를 회전·이동으로 맞춤)\n{seq}")
    ax.legend(fontsize=8)
    ax = axes[1]
    for v, c in (("p0", "#d62728"), ("p5", "#2ca02c")):
        m = [J["summary"]["long7"]["means"][v][k] for k in ("drift_10s", "drift_20s", "drift_30s", "drift_end")]
        ax.plot(range(4), m, marker="o", color=c, label=v.upper())
    ax.set_xticks(range(4), ["10초", "20초", "30초", "끝"])
    ax.set_ylabel("처음 5초로 맞춘 뒤 오차 [cm]")
    ax.set_title("긴 7 평균 흐름 (나)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    dst = RESULTS_DIR / "figures" / "mocap_drift_p5.png"
    fig.savefig(dst, dpi=130)
    print("그림", dst, seq)
    return seq


def figure_p6(res, seq=None):
    """P6 그림 (mocap_drift_p6.png): fresh 30 중 P0 + C1 (가)가 가운데인 시퀀스를 위에서 본 골반 경로(정답, P0 + C1, P6 + C3)와
    fresh 30 평균 흐름. 다시 계산해서 그린다"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import s81_camera_eval as s81
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    P6 = res["p6"]
    J, tau, blend, c3p, omax = P6["judge"], P6["tau"], P6["blend"], P6["c3_p"], P6["omax"]
    rows = J["per_seq"]
    if seq is None:
        seq = sorted(rows, key=lambda s: rows[s]["p0c1"]["traj_rmse"])[len(rows) // 2]   # P0 + C1 (가)가 가운데인 것
    st = "aist_fresh"
    kp, gt, src = dirs(st)
    s81.KP_DIR, s81.GT_DIR = kp, gt
    name = seq.replace("_cAll_", "_c01_")
    zz = with_contact(np.load(src / f"{name}.npz", allow_pickle=True), st, name)
    z = dict(zz)
    z["_seq"] = seq
    bg = dict(np.load(Path(FIG_WORK) / "bg" / BG_DIR[st] / f"{name}.npz", allow_pickle=True))
    d, gi, keep, pos, det, time = frames_of(seq, st, z)
    mp = s81.mp_input(z, None)
    g = d["gt"][gi[keep]] / 100.0
    gt_path = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    ax = axes[0]
    ax.plot(gt_path[det, 0] * 100, gt_path[det, 1] * 100, color="k", lw=1.6, label="정답")
    for v, c, lab0 in (("p0c1", "#d62728", "P0 + C1"), ("p6c3", "#2ca02c", f"P6 + C3 omax={omax}")):
        if v == "p0c1":
            s = postprocess.solve(zz, mp, "c1", bg=bg, path="p0")
        else:
            s = postprocess.solve(zz, mp, "c3", bg=bg, path="p6", path_tau=tau, c3_p=c3p, path_blend=blend, path_omax=omax)
        est = s["world"][pos][keep][:, list(hy.HIPS)].mean(1)[:, [0, 2]]
        P, Q = est[det], gt_path[det]
        Rm, t = rigid2d_fit(P, Q)
        A = P @ Rm + t
        ax.plot(A[:, 0] * 100, A[:, 1] * 100, color=c, lw=1.0, label=f"{lab0} (가) {rows[seq][v]['traj_rmse']:.1f}cm")
    ax.set_aspect("equal")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("z [cm]")
    ax.set_title(f"위에서 본 골반 경로 (전체를 회전·이동으로 맞춤)\n{seq}")
    ax.legend(fontsize=8)
    ax = axes[1]
    for v, c, lab0 in (("p0c1", "#d62728", "P0 + C1"), ("p6c3", "#2ca02c", "P6 + C3")):
        m = [J["means"][v][k] for k in ("drift_10s", "drift_20s", "drift_30s", "drift_end")]
        ax.plot(range(4), m, marker="o", color=c, label=lab0)
    ax.set_xticks(range(4), ["10초", "20초", "30초", "끝"])
    ax.set_ylabel("처음 5초로 맞춘 뒤 오차 [cm]")
    ax.set_title("fresh 30 평균 흐름 (나)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    dst = RESULTS_DIR / "figures" / "mocap_drift_p6.png"
    fig.savefig(dst, dpi=130)
    print("그림", dst, seq)
    return seq


FIG_WORK = "C:/3DMoCap/cam_work"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage0")
    p = sub.add_parser("eval")
    p.add_argument("--work", default="C:/3DMoCap/cam_work")
    p.add_argument("--proc", type=int, default=8)
    p = sub.add_parser("mads")
    p.add_argument("--work", default="C:/3DMoCap/cam_work")
    p.add_argument("--gemx-taichi", required=True)
    p.add_argument("--proc", type=int, default=6)
    sub.add_parser("verdict")
    p = sub.add_parser("p6")
    p.add_argument("--work", default="C:/3DMoCap/cam_work")
    p.add_argument("--gemx-mads", default=None, help="MADS 12 GEM-X(접촉 로짓 포함) 폴더, 참고용")
    p.add_argument("--proc", type=int, default=8)
    p = sub.add_parser("p5")
    p.add_argument("--work", default="C:/3DMoCap/cam_work")
    p.add_argument("--gemx-taichi", required=True)
    p.add_argument("--proc", type=int, default=8)
    p = sub.add_parser("p4")
    p.add_argument("--work", default="C:/3DMoCap/cam_work")
    p.add_argument("--gemx-taichi", required=True)
    p.add_argument("--proc", type=int, default=8)
    p = sub.add_parser("gate")
    p.add_argument("--work", default="C:/3DMoCap/cam_work")
    p = sub.add_parser("figure")
    p.add_argument("--seq", default=None)
    p = sub.add_parser("figure-p5")
    p.add_argument("--seq", default=None)
    p = sub.add_parser("figure-p6")
    p.add_argument("--seq", default=None)
    a = ap.parse_args()
    if a.cmd == "stage0":
        stage0()
    elif a.cmd == "eval":
        tune_and_judge(a.work, a.proc)
    elif a.cmd == "mads":
        judge_mads(a.work, a.gemx_taichi, a.proc)
    elif a.cmd == "p6":
        p6_tune_and_judge(a.work, a.gemx_mads, a.proc)
    elif a.cmd == "p5":
        p5_tune_and_judge(a.work, a.gemx_taichi, a.proc)
    elif a.cmd == "p4":
        p4_tune_and_judge(a.work, a.gemx_taichi, a.proc)
    elif a.cmd == "verdict":
        dst = RESULTS_DIR / "capture" / "mocap_drift.json"
        res = json.load(open(dst, encoding="utf-8"))
        print(json.dumps(verdict(res), ensure_ascii=False, indent=1))
        json.dump(res, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    elif a.cmd == "gate":
        dst = RESULTS_DIR / "capture" / "mocap_drift.json"
        res = json.load(open(dst, encoding="utf-8"))
        g = gate_thr(a.work)
        res["gate"] = dict(threshold=g, reference=gate_ref(a.work, g["thr"]))
        print(json.dumps(dict(g, **{k: {kk: vv for kk, vv in v.items() if kk != "per_seq"} for k, v in res["gate"]["reference"].items()}), ensure_ascii=False, indent=1))
        json.dump(res, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    elif a.cmd == "figure":
        res = json.load(open(RESULTS_DIR / "capture" / "mocap_drift.json", encoding="utf-8"))
        figure(res, a.seq)
    elif a.cmd == "figure-p5":
        res = json.load(open(RESULTS_DIR / "capture" / "mocap_drift.json", encoding="utf-8"))
        figure_p5(res, a.seq)
    elif a.cmd == "figure-p6":
        res = json.load(open(RESULTS_DIR / "capture" / "mocap_drift.json", encoding="utf-8"))
        figure_p6(res, a.seq)


if __name__ == "__main__":
    main()
