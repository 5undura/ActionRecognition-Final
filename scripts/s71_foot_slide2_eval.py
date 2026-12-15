"""
[71단계] 발 미끄러짐 줄이기 2: 디딤 판정 C1, C1F1, 경로 최적화 O1을 s36 F1과 비교한다 (계획: docs/mocap/mocap_foot_slide2.md, 결과를 보기 전에 커밋)

비교 대상 (모두 s36 base = GEM-X + 높이 복원 Ga2 + 규칙 c 위에 하나씩, 몸 전체를 프레임마다 수평으로 옮기는 것만 다름)
  base  s36 base 그대로 (참고)
  F1    s36.world_contact + s36.fix_trajectory (기준)
  C1F1  s70_foot_contact.contact_c1 판정 + s36.fix_trajectory
  O1    s70_foot_contact.contact_c1 판정 + s70_traj_opt.optimize_path (주 변경)
  사후: C2O1 (GEM-X 접촉 확률 판정 + O1, AIST++만)
세트
  aist      AIST++ 처음 30시퀀스: 값 정하기(--tune)와 참고
  aist_new  AIST++ 새 30시퀀스: 확인
  mads      MADS 12시퀀스, 카메라 C0, 15fps: 확인 (s50_mads_eval의 읽기 함수와 같은 평가 프레임)
지표: 발 미끄러짐, MPJPE, PA-MPJPE, 가속도 오차, 골반 높이 RMSE, 이동 경로 RMSE, 바닥 뚫림(평균 깊이, 1cm 넘는 프레임 비율),
      디딤 판정의 정밀도·재현율·F1 점수
판단: O1 − F1 짝 차이(s17.paired)에서 발 미끄러짐 구간 상한 < 0, MPJPE 구간 상한 ≤ +1mm. aist_new와 MADS 둘 다 통과해야 채택.

사용
  python s71_foot_slide2_eval.py --tune                   # AIST++ 처음 30에서 C1 임계값과 O1 가중치 → results/capture/foot_slide2_tune.json
  python s71_foot_slide2_eval.py                          # 세 세트 평가 → results/capture/foot_slide2.json, .md, results/figures/capture_foot_slide2.png
  python s71_foot_slide2_eval.py --tune-c2                # 사후: AIST++ 처음 30에서 C2 확률 임계값 (data/gemx_contact 필요)
  python s71_foot_slide2_eval.py --posthoc                # 사후 C2O1까지 넣어 평가
"""
import argparse
import itertools
import json
import platform
import shutil
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import s17_gt_eval as ev  # noqa: E402
import s18_hmr_to_mediapipe as s18  # noqa: E402
import s20_two_view as s20  # noqa: E402
import s22_hybrid as hy  # noqa: E402
import s36_foot_slide as s36  # noqa: E402
import s50_mads_eval as s50  # noqa: E402
import s70_foot_contact as fc  # noqa: E402
import s70_traj_opt as to  # noqa: E402
from common import DATA_DIR, RESULTS_DIR  # noqa: E402
from s26_flight_fix import height_with_rule  # noqa: E402
from s32_flight_confirm import gemx_mp33_dir  # noqa: E402
from s70_gemx_contact import load_contact_prob  # noqa: E402

AIST_SETS = {"aist": ("aist_keypoints", "aist_gt", "aist"), "aist_new": ("aist_keypoints_new", "aist_gt_new", "aist_new")}
VARIANTS = ["base", "F1", "C1F1", "O1"]
POSTHOC = ["C2O1"]
KO = {"base": "base: GEM-X + 높이 복원 + 규칙 c (참고)", "F1": "F1 s36 이동 경로 고치기 (기준)", "C1F1": "C1F1 C1 판정 + F1",
      "O1": "O1 C1 판정 + 경로 최적화 (주 변경)", "C2O1": "C2O1 GEM-X 접촉 판정 + 경로 최적화 (사후)"}
KEYS = ["foot_slide", "mpjpe_cam_all", "pa_mpjpe_all", "accel", "height_rmse", "traj_rmse", "pen_depth", "pen_frac"]
KEY_KO = {"foot_slide": "발 미끄러짐 [cm/s]", "mpjpe_cam_all": "MPJPE [mm]", "pa_mpjpe_all": "PA-MPJPE [mm]", "accel": "가속도 오차 [m/s²]",
          "height_rmse": "골반 높이 RMSE [cm]", "traj_rmse": "이동 경로 RMSE [cm]", "pen_depth": "바닥 뚫림 평균 [cm]", "pen_frac": "1cm 넘게 뚫린 비율"}
GRID_C1 = dict(h=[0.03, 0.05, 0.08, 0.12], v=[0.3, 0.5, 0.8, 1.2], k=[None, 0.05, 0.1, 0.2, 0.3, 0.5])
GRID_O1 = dict(wb=[0.0, 0.01, 0.03, 0.1, 0.3, 1.0], wc=[1.0, 10.0, 100.0, 1000.0])
GRID_C2 = [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]
TUNE = RESULTS_DIR / "capture" / "foot_slide2_tune.json"
S36_CHECK = {"aist": (53.8, 44.8), "aist_new": (50.3, 39.8)}
S50_CHECK = 13.2
FEET_PTS = [29, 30, 31, 32]


def penetration(Wk, m):
    """뒤꿈치·발끝 4점 중 가장 낮은 점이 바닥 아래로 들어간 깊이 [cm]의 평균, 1cm 넘게 들어간 프레임 비율 (평가 프레임 m)"""
    low = Wk[m][:, FEET_PTS, 1].min(1)
    depth = np.maximum(0.0, -low) * 100
    return float(depth.mean()), float((depth > 1.0).mean())


def build_worlds(base, fps, cam, mp, params, c2prob=None, only=None):
    """비교 대상의 세계 좌표와 판정. cam: dict(C, R, K), mp: dict(img, vis, det) (base와 같은 프레임)"""
    static = fc.static_frames(cam["R"])
    c_f1 = s36.world_contact(base, fps)
    p1 = params["c1"]
    c_c1 = fc.contact_c1(base, fps, p1["h"], p1["v"], p1["k"], img=mp["img"], vis=mp["vis"], det=mp["det"], static=static)
    contacts = dict(F1=c_f1, C1=c_c1)
    worlds, sec = dict(base=base), {}
    want = lambda v: only is None or v in only                                    # noqa: E731
    if want("F1"):
        worlds["F1"] = s36.fix_trajectory(base, c_f1)[0]
    if want("C1F1"):
        worlds["C1F1"] = s36.fix_trajectory(base, c_c1)[0]
    o = params.get("o1")
    opt = lambda c: to.optimize_path(base, c, wa=1.0, wb=o["wb"], wc=o["wc"], C=cam["C"], R=cam["R"], K=cam["K"], **mp)   # noqa: E731
    if o is not None and want("O1"):
        t0 = time.time()
        worlds["O1"], _, info = opt(c_c1)
        sec["O1"] = time.time() - t0
        sec["O1_iters"] = info["lsqr_iters"]
    if c2prob is not None:
        contacts["C2"] = fc.gemx_contact(c2prob, fps, params["c2"]["p"]) if "c2" in params else None
        if o is not None and contacts["C2"] is not None and want("C2O1"):
            worlds["C2O1"] = opt(contacts["C2"])[0]
    return worlds, contacts, sec, static


# ------------------------------------------------------------------ AIST++
def aist_mp(seq, kp_dir, gt_dir):
    d = ev.load_sequence(seq, kp_dir, gt_dir)
    t = np.arange(d["frames"].min(), d["frames"].max() + 1)
    im = d["image"][t].astype(np.float64)
    return d, t, dict(img=im[..., :2], vis=im[..., 3], det=np.isin(t, d["frames"]))


def aist_c2prob(set_name, seq, d, t):
    p = DATA_DIR / "gemx_contact" / set_name / (seq.replace("_cAll_", "_c01_") + ".npz")
    if not p.exists():
        return None
    src, prob = load_contact_prob(p)
    pos = np.searchsorted(src, d["src_frames"][t])
    assert (src[np.clip(pos, 0, len(src) - 1)] == d["src_frames"][t]).all(), f"{seq}: 접촉 값 프레임이 맞지 않음"
    return prob[pos]


def aist_seqs(set_name):
    kp_name, gt_name, out_name = AIST_SETS[set_name]
    kp_dir, gt_dir, src = DATA_DIR / kp_name / "fps30", DATA_DIR / gt_name, DATA_DIR / "gemx_out" / out_name
    seqs, excluded = [], {}
    for s in (gt_dir / "subset.txt").read_text().split():                       # 빼는 규칙은 s32, s36과 같다
        if not (kp_dir / f"{s}.npz").exists():
            excluded[s] = "MediaPipe 키포인트 없음"
        elif len(ev.load_sequence(s, kp_dir, gt_dir)["frames"]) < 30:
            excluded[s] = "MediaPipe 검출 30프레임 미만"
        elif not (src / (s.replace("_cAll_", "_c01_") + ".npz")).exists():
            excluded[s] = "GEM-X 결과 없음"
        else:
            seqs.append(s)
    return seqs, excluded, kp_dir, gt_dir, src


def aist_run(set_name, params, collect=None, posthoc=False):
    """collect가 함수면 평가 대신 시퀀스마다 collect(seq, 재료)를 부른다 (--tune)"""
    seqs, excluded, kp_dir, gt_dir, src = aist_seqs(set_name)
    thr_c = json.load(open(RESULTS_DIR / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]
    thr = dict(fast=thr_c["fast_ankle_speed_mps"], rot=thr_c["rot_yaw_rate_dps"])
    stash, per = {}, {}

    def extra(W, info):
        fps, seq = info["fps"], info["seq"]
        h, _, _ = height_with_rule(hy.to_npz_frame(W, info["R"]), info["img_gv"], fps, "c", W)
        base = hy.set_pelvis_height(W, h)
        d, t, mp = aist_mp(seq, kp_dir, gt_dir)
        assert len(t) == len(W)
        K = np.load(src / (seq.replace("_cAll_", "_c01_") + ".npz"))["K"].astype(np.float64)
        cam = dict(C=info["C"], R=info["R"], K=K)
        c2prob = aist_c2prob(set_name, seq, d, t) if (posthoc or collect is not None) else None
        if collect is not None:
            stash[seq] = dict(base=base, fps=fps, cam=cam, mp=mp, keep=info["keep"], c2prob=c2prob)
            return {}
        worlds, contacts, sec, static = build_worlds(base, fps, cam, mp, params, c2prob)
        stash[seq] = dict(worlds=worlds, contacts=contacts, sec=sec, keep=info["keep"], static=float(static.mean()))
        return worlds

    tmp = gemx_mp33_dir(src)
    orig = hy.smplx_to_mp33
    try:
        hy.smplx_to_mp33, hy.EXTRA_WORLDS = (lambda J, names: J), extra
        for s in seqs:
            r = hy.evaluate(s, kp_dir, gt_dir, tmp, thr)
            st = stash.pop(s)
            d = ev.load_sequence(s, kp_dir, gt_dir)                              # 정답 쪽: s22.evaluate, s36과 같은 프레임 맞추기
            t = np.arange(d["frames"].min(), d["frames"].max() + 1)
            keep = st["keep"]
            gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)[keep]
            det = np.isin(t, d["frames"])[keep]
            g = d["gt"][gi] / 100.0
            gt_path = g[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
            gt_c = hy.gt_foot_contact(d["gt"])[gi]
            consecutive = det.copy()
            consecutive[1:] &= det[:-1]
            gt_ank = d["gt"][gi][:, [ev.L_AN, ev.R_AN]] / 100.0
            if collect is not None:
                collect(s, dict(**st, det=det, gt_c=gt_c, consecutive=consecutive, gt_path=gt_path, r=r))
                continue
            o = dict(n_eval=r["n_eval"], gt_slide=r["gt_slide"], g0_slide=r["variants"]["G0"]["foot_slide"], sec=st["sec"],
                     static_ratio=st["static"], variants={}, contact={})
            for name, c in st["contacts"].items():
                if c is not None:
                    o["contact"][name] = fc.counts(c[keep], gt_c, det)
            for v, Wx in st["worlds"].items():
                m_ = r["variants"][v]
                Wk = Wx[keep]
                path = Wk[:, hy.HIPS].mean(1)[:, [0, 2]]
                pd, pf = penetration(Wk, det)
                o["variants"][v] = dict(foot_slide=m_["foot_slide"], mpjpe_cam_all=m_["mpjpe_cam_all"], pa_mpjpe_all=m_["pa_mpjpe_all"],
                                        accel=m_["accel"], height_rmse=m_["height_rmse"], traj_rmse=s36.rigid2d_rmse(path[det], gt_path[det]) * 100,
                                        pen_depth=pd, pen_frac=pf)
            o["ankle_trace"] = dict(gt=gt_ank[:, :, [0, 2]].tolist(), **{v: st["worlds"][v][keep][:, hy.ANKLES][:, :, [0, 2]].tolist()
                                                                        for v in ("base", "F1", "O1") if v in st["worlds"]})
            per[s] = o
            vv = o["variants"]
            print(f"[{set_name}] {s}: 미끄러짐 base {vv['base']['foot_slide'] or float('nan'):.1f} F1 {vv['F1']['foot_slide'] or float('nan'):.1f} "
                  f"C1F1 {vv['C1F1']['foot_slide'] or float('nan'):.1f} O1 {vv['O1']['foot_slide'] or float('nan'):.1f} cm/s", flush=True)
    finally:
        hy.smplx_to_mp33, hy.EXTRA_WORLDS = orig, None
        shutil.rmtree(tmp, ignore_errors=True)
    return per, excluded


# ------------------------------------------------------------------ MADS
def mads_prep(name, cam_i=0):
    """s50_mads_eval.evaluate 와 같은 읽기와 평가 프레임 (GEM-X + 높이 복원 + 규칙 c 까지)"""
    FPS = s50.FPS
    g = np.load(DATA_DIR / "mads_gt" / f"{name}.npz")
    gt = s50.interp_nan(g["kp3d"].astype(np.float64))
    valid = g["valid"]
    n = len(gt)
    kp = DATA_DIR / "mads_keypoints" / f"C{cam_i}" / f"{name}.npz"
    z = np.load(kp, allow_pickle=True)
    frames, _ = s50.pp.provided_load(kp)
    t = np.arange(frames.min(), frames.max() + 1)
    t = t[t < n]
    det = np.isin(t, frames)
    hm = {est: s50.load_hmr(est, cam_i, name, n) for est in ("gvhmr", "gemx")}
    m = det & valid[t] & hm["gvhmr"]["has"][t] & hm["gemx"]["has"][t]
    h = hm["gemx"]
    C, W = s50.fill_frames(h["C"], h["has"])[t], s50.fill_frames(h["W"], h["has"])[t]
    R = hy.world_to_cam_rot(W, C)
    img_gx = s18.project(C, h["K"])[..., :2].astype(np.float64)
    hgt, _, _ = height_with_rule(hy.to_npz_frame(W, R), img_gx, FPS, "c", W)
    base = hy.set_pelvis_height(W, hgt)
    im = z["image"][t].astype(np.float64)
    gt_c = s50.gt_foot_contact(gt, FPS)[t] & m[:, None]
    consecutive = m.copy()
    consecutive[1:] &= m[:-1]
    consecutive[0] = False
    q = C * s50.FLIP
    pose = q - q[:, s50.HIPS].mean(1, keepdims=True)
    sig = s50.gt_signals(gt, FPS)
    air = sig["air"][t]
    jumps = [(s, e) for s, e in ev.runs_min(air, max(3, int(round(0.1 * FPS)))) if s > 0 and e < len(t) - 1]
    return dict(name=name, act=str(g["act"]), fps=FPS, base=base, cam=dict(C=C, R=R, K=h["K"]), mp=dict(img=im[..., :2], vis=im[..., 3], det=det),
                m=m, gt=gt, t=t, gt_c=gt_c, consecutive=consecutive, pose=pose, gt_h=sig["pelvis_h"][t], jumps=jumps,
                gt_path=(gt[t][:, [ev.L_HIP, ev.R_HIP]].mean(1) / 100.0)[:, [0, 2]], Rg=g["R"][cam_i], tg=g["t"][cam_i])


def mads_run(params):
    names = (DATA_DIR / "mads_gt" / "subset.txt").read_text().split()
    per = {}
    for name in names:
        p = mads_prep(name)
        FPS, m = p["fps"], p["m"]
        worlds, contacts, sec, static = build_worlds(p["base"], FPS, p["cam"], p["mp"], params)
        g_cam = ev.centered((p["gt"][p["t"]] @ p["Rg"].T + p["tg"]) * s50.FLIP / 100.0)
        acc_g = np.zeros_like(g_cam)
        acc_g[1:-1] = (g_cam[2:] - 2 * g_cam[1:-1] + g_cam[:-2]) * FPS ** 2
        vpose, fr = s20.measure(dict(g_cam=g_cam, fps=FPS, acc_g=acc_g), p["pose"], m)
        for key in ("mpjpe_cam", "pa_mpjpe"):                                      # s50.summarize 와 같은 평균 (평가 프레임의 유한값)
            x = fr[key][m]
            vpose[f"{key}_all"] = float(x[np.isfinite(x)].mean())
        mp_ = m.copy()
        o = dict(act=p["act"], n_eval=int(m.sum()), sec=sec, static_ratio=float(static.mean()),
                 gt_slide=hy.foot_slide(p["gt"][p["t"]][:, [ev.L_AN, ev.R_AN]] / 100.0, p["gt_c"], p["consecutive"], FPS),
                 variants={}, contact={k: fc.counts(c, p["gt_c"], mp_) for k, c in contacts.items() if c is not None})
        for v, Wx in worlds.items():
            pd, pf = penetration(Wx, m)
            path = Wx[:, s50.HIPS].mean(1)[:, [0, 2]]
            o["variants"][v] = dict(foot_slide=hy.foot_slide(Wx[:, s50.ANKLES], p["gt_c"], p["consecutive"], FPS),
                                    mpjpe_cam_all=vpose["mpjpe_cam_all"], pa_mpjpe_all=vpose["pa_mpjpe_all"], accel=vpose["accel"],
                                    height_rmse=ev.height_metrics(Wx[:, s50.HIPS, 1].mean(1), p["gt_h"], m, p["jumps"])["height_rmse"],
                                    traj_rmse=s36.rigid2d_rmse(path[m], p["gt_path"][m]) * 100, pen_depth=pd, pen_frac=pf)
        per[name] = o
        vv = o["variants"]
        print(f"[mads] {name}: 미끄러짐 base {vv['base']['foot_slide'] or float('nan'):.1f} F1 {vv['F1']['foot_slide'] or float('nan'):.1f} "
              f"C1F1 {vv['C1F1']['foot_slide'] or float('nan'):.1f} O1 {vv['O1']['foot_slide'] or float('nan'):.1f} cm/s", flush=True)
    return per


# ------------------------------------------------------------------ 모으기
def summarize(per, variants):
    col = lambda v, k: {s: per[s]["variants"][v][k] for s in per if v in per[s]["variants"]}   # noqa: E731
    mean = lambda dct: float(np.mean([x for x in dct.values() if x is not None])) if dct else None   # noqa: E731
    vs = [v for v in variants if all(v in per[s]["variants"] for s in per)]
    summ = dict(n=len(per), variants=vs, means={v: {k: mean(col(v, k)) for k in KEYS} for v in vs},
                gt_slide=mean({s: per[s]["gt_slide"] for s in per}),
                n_slide=sum(per[s]["variants"]["base"]["foot_slide"] is not None for s in per))
    summ["minus_F1"] = {v: {k: ev.paired(col("F1", k), col(v, k)) for k in KEYS} for v in vs if v != "F1"}
    if "C2O1" in vs:
        summ["C2O1_minus_O1"] = {k: ev.paired(col("O1", k), col("C2O1", k)) for k in KEYS}
    cs = {}
    for name in ("F1", "C1", "C2"):
        if all(name in per[s]["contact"] for s in per):
            c = {k: sum(per[s]["contact"][name][k] for s in per) for k in ("tp", "n_pred", "n_gt", "n")}
            cs[name] = fc.prf(c)
    summ["contact"] = cs
    o = summ["minus_F1"]["O1"]
    summ["verdict"] = dict(slide_upper=o["foot_slide"]["ci"][1], mpjpe_upper=o["mpjpe_cam_all"]["ci"][1],
                           passed=bool(o["foot_slide"]["ci"][1] < 0 and o["mpjpe_cam_all"]["ci"][1] <= 1.0))
    if "C2O1" in vs:
        c = summ["minus_F1"]["C2O1"]
        summ["verdict_c2"] = dict(passed=bool(c["foot_slide"]["ci"][1] < 0 and c["mpjpe_cam_all"]["ci"][1] <= 1.0))
    secs = [per[s]["sec"].get("O1") for s in per if per[s]["sec"].get("O1") is not None]
    summ["o1_seconds"] = dict(total=float(np.sum(secs)), per_seq_mean=float(np.mean(secs)))
    summ["static_ratio_mean"] = float(np.mean([per[s]["static_ratio"] for s in per]))
    return summ


def stop_checks(res):
    bad = []
    for set_name, (b, f) in S36_CHECK.items():
        if set_name in res:
            m = res[set_name]["summary"]["means"]
            if abs(m["base"]["foot_slide"] - b) > 0.1 or abs(m["F1"]["foot_slide"] - f) > 0.1:
                bad.append(f"{set_name}: base {m['base']['foot_slide']:.2f} F1 {m['F1']['foot_slide']:.2f} (s36 {b}, {f})")
    if "mads" in res and abs(res["mads"]["summary"]["means"]["base"]["foot_slide"] - S50_CHECK) > 0.1:
        bad.append(f"mads base {res['mads']['summary']['means']['base']['foot_slide']:.2f} (s50 {S50_CHECK})")
    for set_name in [x for x in ("aist", "aist_new", "mads") if x in res]:
        for s, o in res[set_name]["per_seq"].items():
            mb = o["variants"]["base"]["mpjpe_cam_all"]
            for v, x in o["variants"].items():
                if mb is not None and x["mpjpe_cam_all"] is not None and abs(x["mpjpe_cam_all"] - mb) > 0.01:
                    bad.append(f"{set_name} {s} {v}: MPJPE {x['mpjpe_cam_all']:.3f} base {mb:.3f}")
    return bad


# ------------------------------------------------------------------ 값 정하기 (AIST++ 처음 30)
def tune():
    items = {}
    aist_run("aist", params={}, collect=lambda s, x: items.__setitem__(s, x))
    t0 = time.time()
    # C1: 정답 디딤 대비 F1 점수 (발·프레임 단위, MediaPipe 검출 프레임)
    grid = []
    for h, v, k in itertools.product(GRID_C1["h"], GRID_C1["v"], GRID_C1["k"]):
        c = dict(tp=0, n_pred=0, n_gt=0, n=0)
        for s, x in items.items():
            static = fc.static_frames(x["cam"]["R"])
            pred = fc.contact_c1(x["base"], x["fps"], h, v, k, img=x["mp"]["img"], vis=x["mp"]["vis"], det=x["mp"]["det"], static=static)
            for key, val in fc.counts(pred[x["keep"]], x["gt_c"], x["det"]).items():
                c[key] += val
        grid.append(dict(h=h, v=v, k=k, **fc.prf(c)))
    best_c1 = max(grid, key=lambda r: r["f1"])
    f1_ref = {}
    for s, x in items.items():                                                  # s36 판정의 같은 값 (참고)
        f1_ref[s] = fc.counts(s36.world_contact(x["base"], x["fps"])[x["keep"]], x["gt_c"], x["det"])
    ref = fc.prf({k: sum(f1_ref[s][k] for s in f1_ref) for k in ("tp", "n_pred", "n_gt", "n")})
    # O1: 이동 경로 RMSE 평균이 F1보다 크지 않은 조합 중 발 미끄러짐 평균이 가장 작은 것
    p1 = dict(h=best_c1["h"], v=best_c1["v"], k=best_c1["k"])

    def slide_traj(Wx, x):
        Wk = Wx[x["keep"]]
        path = Wk[:, hy.HIPS].mean(1)[:, [0, 2]]
        return hy.foot_slide(Wk[:, hy.ANKLES], x["gt_c"], x["consecutive"], x["fps"]), s36.rigid2d_rmse(path[x["det"]], x["gt_path"][x["det"]]) * 100

    f1_vals = [slide_traj(s36.fix_trajectory(x["base"], s36.world_contact(x["base"], x["fps"]))[0], x) for x in items.values()]
    f1_slide, f1_traj = float(np.mean([a for a, _ in f1_vals if a is not None])), float(np.mean([b for _, b in f1_vals]))
    c1s = {s: fc.contact_c1(x["base"], x["fps"], p1["h"], p1["v"], p1["k"], img=x["mp"]["img"], vis=x["mp"]["vis"], det=x["mp"]["det"],
                            static=fc.static_frames(x["cam"]["R"])) for s, x in items.items()}
    grid_o = []
    for wb, wc in itertools.product(GRID_O1["wb"], GRID_O1["wc"]):
        vals = []
        for s, x in items.items():
            Wo = to.optimize_path(x["base"], c1s[s], wa=1.0, wb=wb, wc=wc, C=x["cam"]["C"], R=x["cam"]["R"], K=x["cam"]["K"], **x["mp"])[0]
            vals.append(slide_traj(Wo, x))
        grid_o.append(dict(wb=wb, wc=wc, foot_slide=float(np.mean([a for a, _ in vals if a is not None])), traj_rmse=float(np.mean([b for _, b in vals]))))
        print(f"[tune O1] wb {wb} wc {wc}: 미끄러짐 {grid_o[-1]['foot_slide']:.1f}, 경로 {grid_o[-1]['traj_rmse']:.1f}", flush=True)
    ok = [r for r in grid_o if r["traj_rmse"] <= f1_traj]
    best_o = min(ok, key=lambda r: r["foot_slide"]) if ok else min(grid_o, key=lambda r: r["traj_rmse"])
    out = dict(rule_c1="AIST++ 처음 30, 정답 디딤 대비 F1 점수 최대", rule_o1="이동 경로 RMSE 평균 ≤ F1, 그중 발 미끄러짐 평균 최소 (없으면 경로 최소)",
               c1=p1, c1_score=best_c1, f1_contact_score=ref, o1=dict(wb=best_o["wb"], wc=best_o["wc"]), o1_score=best_o, o1_fallback=not ok,
               f1_slide=f1_slide, f1_traj=f1_traj, grid_c1=grid, grid_o1=grid_o, seconds=time.time() - t0)
    old = json.load(open(TUNE, encoding="utf-8")) if TUNE.exists() else {}
    if "c2" in old:
        out["c2"], out["c2_grid"] = old["c2"], old.get("c2_grid")
    json.dump(out, open(TUNE, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("c1", "c1_score", "f1_contact_score", "o1", "o1_score", "f1_slide", "f1_traj")}, indent=1, ensure_ascii=False))


def tune_c2():
    """사후: GEM-X 접촉 확률 임계값 p (AIST++ 처음 30, 정답 디딤 대비 F1 점수 최대)"""
    items = {}
    aist_run("aist", params={}, collect=lambda s, x: items.__setitem__(s, x))
    missing = [s for s, x in items.items() if x["c2prob"] is None]
    if missing:
        raise SystemExit(f"접촉 값이 없는 시퀀스: {missing}")
    grid = []
    for p in GRID_C2:
        c = dict(tp=0, n_pred=0, n_gt=0, n=0)
        for x in items.values():
            for key, val in fc.counts(fc.gemx_contact(x["c2prob"], x["fps"], p)[x["keep"]], x["gt_c"], x["det"]).items():
                c[key] += val
        grid.append(dict(p=p, **fc.prf(c)))
    best = max(grid, key=lambda r: r["f1"])
    out = json.load(open(TUNE, encoding="utf-8"))
    out["c2"], out["c2_grid"] = dict(p=best["p"], score=best), grid
    json.dump(out, open(TUNE, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out["c2"], indent=1, ensure_ascii=False))


# ------------------------------------------------------------------ 표와 그림
def fmt_p(p, nd=1):
    return f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}] ({p['n_lower']}/{p['n']})"


def write_md(res, path):
    tp = res["params"]
    k = tp["c1"]["k"]
    L = ["# 발 미끄러짐 줄이기 2 (s71_foot_slide2_eval.py)", "",
         "계획과 해석: `docs/mocap/mocap_foot_slide2.md`. 모든 비교 대상은 몸 전체를 프레임마다 수평으로 옮기는 것만 다르다. 짝 차이는 시퀀스 단위 부트스트랩 95% 구간(1만 번, 시드 0), 괄호는 낮아진 시퀀스 수.",
         f"정한 값 (AIST++ 처음 30): C1 높이 {tp['c1']['h'] * 100:.0f}cm, 3D 속도 {tp['c1']['v']} m/s, 화면 단서 {'끔' if k is None else f'{k} 몸/초'}. "
         f"O1 가중치 wa 1, wb {tp['o1']['wb']}, wc {tp['o1']['wc']}." + (f" 사후 C2 확률 임계값 {tp['c2']['p']}." if "c2" in tp else ""), ""]
    for set_name, title in (("aist_new", "AIST++ 새 30시퀀스 (확인)"), ("mads", "MADS 12시퀀스, C0, 15fps (확인)"), ("aist", "AIST++ 처음 30시퀀스 (값을 정한 세트, 참고)")):
        if set_name not in res:
            continue
        s = res[set_name]["summary"]
        L += [f"## {title}", "", f"정답 발목으로 같은 방식으로 잰 발 미끄러짐 {s['gt_slide']:.1f} cm/s. 고정 카메라 구간으로 본 프레임 비율 평균 {s['static_ratio_mean']:.2f}.", "",
              "| 비교 대상 | " + " | ".join(KEY_KO[k_] for k_ in KEYS) + " |", "|---|" + "---|" * len(KEYS)]
        for v in s["variants"]:
            mm = s["means"][v]
            L.append(f"| {KO[v]} | " + " | ".join("-" if mm[k_] is None else (f"{mm[k_]:.2f}" if k_ in ("height_rmse", "pen_depth", "pen_frac") else f"{mm[k_]:.1f}") for k_ in KEYS) + " |")
        L += ["", "| 짝 차이 (− F1) | 발 미끄러짐 | MPJPE | 이동 경로 RMSE | 가속도 오차 |", "|---|---|---|---|---|"]
        for v, d in s["minus_F1"].items():
            L.append(f"| {v} − F1 | {fmt_p(d['foot_slide'])} | {fmt_p(d['mpjpe_cam_all'], 2)} | {fmt_p(d['traj_rmse'])} | {fmt_p(d['accel'], 2)} |")
        if "C2O1_minus_O1" in s:
            d = s["C2O1_minus_O1"]
            L.append(f"| C2O1 − O1 (사후) | {fmt_p(d['foot_slide'])} | {fmt_p(d['mpjpe_cam_all'], 2)} | {fmt_p(d['traj_rmse'])} | {fmt_p(d['accel'], 2)} |")
        L += ["", "| 디딤 판정 | 정밀도 | 재현율 | F1 점수 | 디딤으로 본 비율 | 정답 디딤 비율 |", "|---|---|---|---|---|---|"]
        for name, c in s["contact"].items():
            lab = {"F1": "s36 (F1의 판정)", "C1": "C1", "C2": "C2 GEM-X 접촉 (사후)"}[name]
            L.append(f"| {lab} | {c['precision']:.2f} | {c['recall']:.2f} | {c['f1']:.2f} | {c['pred_ratio']:.2f} | {c['gt_ratio']:.2f} |")
        vd = s["verdict"]
        L += ["", f"- O1 판정: 발 미끄러짐 짝 차이 상한 {vd['slide_upper']:+.2f} (< 0 이어야), MPJPE 상한 {vd['mpjpe_upper']:+.3f} (≤ +1mm) → {'통과' if vd['passed'] else '통과 못 함'}",
              f"- O1 풀이 시간: 시퀀스당 평균 {s['o1_seconds']['per_seq_mean']:.2f}초, 합계 {s['o1_seconds']['total']:.1f}초"]
        if "verdict_c2" in s:
            L.append(f"- 사후 C2O1 판정 (같은 기준, − F1): {'통과' if s['verdict_c2']['passed'] else '통과 못 함'}")
        if res[set_name].get("excluded"):
            L.append(f"- 뺀 시퀀스: {res[set_name]['excluded']}")
        L.append("")
    if "mads" in res:
        L += ["## MADS 동작별 (참고)", "", "| 동작 | " + " | ".join(f"{v} 발 미끄러짐" for v in res["mads"]["summary"]["variants"]) + " |",
              "|---|" + "---|" * len(res["mads"]["summary"]["variants"])]
        for act in ("Kata", "Taichi"):
            ps = {k_: v for k_, v in res["mads"]["per_seq"].items() if v["act"] == act}
            L.append(f"| {act} | " + " | ".join(f"{np.mean([p['variants'][v]['foot_slide'] for p in ps.values() if p['variants'][v]['foot_slide'] is not None]):.1f}"
                                              for v in res["mads"]["summary"]["variants"]) + " |")
        L.append("")
    if "aist_new" in res and "mads" in res:
        adopt = all(res[s_]["summary"]["verdict"]["passed"] for s_ in ("aist_new", "mads"))
        L += [f"## 종합: O1 채택 {'함' if adopt else '안 함'} (aist_new와 MADS 둘 다 통과해야 채택)", ""]
    else:
        L += ["## 종합: 이 실행에는 aist_new와 MADS가 다 들어 있지 않아 O1 채택 판정을 하지 않는다 (results/capture/foot_slide2.md 참고)", ""]
    L += [
          f"## 환경", "", f"- {res['env']}", f"- 멈춤 규칙 확인: {res['stop'] or '모두 통과'}", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def figure(res, path):
    sets = [s for s in ("aist", "aist_new", "mads") if s in res]
    vs = res[sets[0]]["summary"]["variants"]
    fig = plt.figure(figsize=(13, 4.2))
    ax0 = fig.add_subplot(1, 2, 1)
    cols = {"base": "#c2c2c2", "F1": "#666666", "C1F1": "#7fb2ee", "O1": "#257de0", "C2O1": "#f47230"}
    w = 0.8 / (len(vs) + 1)
    for i, s in enumerate(sets):
        sm = res[s]["summary"]
        for j, v in enumerate(vs):
            if v in sm["means"]:
                val = sm["means"][v]["foot_slide"]
                ax0.bar(i + j * w, val, w, color=cols[v], label=v if i == 0 else None)
                ax0.text(i + j * w, val, f"{val:.0f}", ha="center", va="bottom", fontsize=7)
        ax0.bar(i + len(vs) * w, sm["gt_slide"], w, color="white", edgecolor="#191919", label="ground truth" if i == 0 else None)
    lab = {"aist": "AIST++ first 30 (tuning)", "aist_new": "AIST++ new 30", "mads": "MADS 12 (15fps)"}
    ax0.set_xticks([i + w * len(vs) / 2 for i in range(len(sets))], [lab[s] for s in sets], fontsize=8)
    ax0.set_title("Foot sliding at ground-truth contact (cm/s)", loc="left", fontsize=10)
    ax0.legend(fontsize=7, frameon=False)
    seq = res.get("trace_seq")
    if seq:
        tr = res["aist_new"]["per_seq"][seq]["ankle_trace"]
        ax1 = fig.add_subplot(1, 2, 2)
        fps = 30.0
        for key, c in (("gt", "#191919"), ("base", "#c2c2c2"), ("F1", "#666666"), ("O1", "#257de0")):
            a = np.asarray(tr[key])[:, 0]
            sp = np.linalg.norm(np.diff(a, axis=0), axis=1) * fps * 100
            ax1.plot(np.arange(len(sp)) / fps, sp, color=c, lw=1, label=key)
        ax1.set_title(f"Left ankle horizontal speed (cm/s), {seq}", loc="left", fontsize=10)
        ax1.set_xlabel("s")
        ax1.set_ylim(0, 300)
        ax1.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-c2", action="store_true")
    ap.add_argument("--posthoc", action="store_true", help="사후 C2O1 (data/gemx_contact 필요, AIST++만)")
    ap.add_argument("--sets", nargs="*", default=["aist", "aist_new", "mads"])
    a = ap.parse_args()
    if a.tune:
        return tune()
    if a.tune_c2:
        return tune_c2()
    params = json.load(open(TUNE, encoding="utf-8"))
    if not a.posthoc:
        params = {k: v for k, v in params.items() if k != "c2"}
    t0 = time.time()
    res = dict(params={k: params[k] for k in ("c1", "o1", "c2") if k in params})
    variants = VARIANTS + (POSTHOC if a.posthoc else [])
    for s in a.sets:
        per, excl = (mads_run(params), {}) if s == "mads" else aist_run(s, params, posthoc=a.posthoc)
        res[s] = dict(summary=summarize(per, variants), per_seq=per, excluded=excl)
    res["stop"] = stop_checks(res)
    res["seconds"] = time.time() - t0
    res["env"] = dict(platform=platform.platform(), python=platform.python_version(), processor=platform.processor(), cpu_count=__import__("os").cpu_count(),
                      note="O1·판정·평가는 CPU만 씀 (scipy.sparse.linalg.lsqr)")
    if "aist_new" in res:                                                           # 그림의 발목 속도: aist_new에서 F1과 O1의 차이가 중앙값인 시퀀스
        pv = res["aist_new"]["per_seq"]
        diffs = {s: pv[s]["variants"]["O1"]["foot_slide"] - pv[s]["variants"]["F1"]["foot_slide"] for s in pv
                 if pv[s]["variants"]["O1"]["foot_slide"] is not None and pv[s]["variants"]["F1"]["foot_slide"] is not None}
        med = np.median(list(diffs.values()))
        res["trace_seq"] = min(diffs, key=lambda s: abs(diffs[s] - med))
    out = RESULTS_DIR / "capture" / ("foot_slide2_posthoc" if a.posthoc else "foot_slide2")
    figure(res, RESULTS_DIR / "figures" / ("capture_foot_slide2_posthoc.png" if a.posthoc else "capture_foot_slide2.png"))
    for s in ("aist", "aist_new", "mads"):                                           # json에는 발목 궤적을 그림의 시퀀스만 남긴다
        for q, o in res.get(s, {}).get("per_seq", {}).items():
            if q != res.get("trace_seq"):
                o.pop("ankle_trace", None)
    json.dump(res, open(out.with_suffix(".json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(res, out.with_suffix(".md"))
    if res["stop"]:
        print("[멈춤 규칙] " + "; ".join(res["stop"]))


if __name__ == "__main__":
    main()
