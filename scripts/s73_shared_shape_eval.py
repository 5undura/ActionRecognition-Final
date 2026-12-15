"""
[73단계] GEM-X 조각마다 몸 크기 고정(--shared-shape)을 AIST++ 정답과 MADS 태극권으로 잰다 (계획: docs/mocap/mocap_shared_shape.md, 결과를 보기 전에 커밋)

AIST++ 30초 넘는 8시퀀스를 colab/gemx_batch.py 로 다섯 가지로 돌린 결과(<root>/c0 ~ c4)를 비교한다.
  c0 조각 없이 한 번에, c1 --chunk-sec 20, c2 c1 + --align-chunks, c3 c2 + --shared-shape S1, c4 c2 + --shared-shape S2
지표 (정의는 기존 스크립트를 그대로 부름)
  mpjpe_cam_all, pa_mpjpe_all, accel        s22_hybrid.evaluate 의 G0 (s29와 같음)
  height_rmse_g0                             G0 골반 높이 RMSE (GEM-X 세계 좌표 그대로) [cm]
  traj_rmse                                  G0 골반 x-z 경로를 정답에 2D 강체로 맞춘 RMSE (s71, s36.rigid2d_rmse) [cm]
  height_rmse_pp, foot_slide                 mocap/postprocess.solve 최종 세계 좌표(높이 복원 ce + C1 + F1)로 s22와 같은 식
  offset_spread_mm, bvh_rt_mean_mm, bvh_rt_max_mm   mocap/postprocess.process 보고 파일
  boundary_jump_cm                           chunk_of_frame이 바뀐 첫 프레임의 joints_global 0번 관절 한 프레임 이동, 경계 중 최대
  (c0은 c2의 경계 프레임에서 잰 값을 참고로)
MADS (--mads): 태극권 6개를 <mads-root>/<이름>/C0 결과로 s50_mads_eval.evaluate (gemx, gemx_hc)와 BVH 뼈 길이 흔들림.
출력: results/capture/mocap_shared_shape.json (--mads 는 같은 파일의 mads 항목에 더함)
사용 (numpy·scipy·matplotlib이 있는 환경, 예: gvhmr_env):
  python s73_shared_shape_eval.py --root C:/3DMoCap/ss_work/out
  python s73_shared_shape_eval.py --mads C:/3DMoCap/ss_work/mads_out --mads-runs old c2 c3
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import s17_gt_eval as ev
import s22_hybrid as hy
import s36_foot_slide as s36
from common import DATA_DIR, RESULTS_DIR
from s32_flight_confirm import gemx_mp33_dir

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "mocap"))
import postprocess  # noqa: E402

SEQS = {"gBR_sFM_c01_d04_mBR0_ch01": "aist", "gBR_sFM_c01_d04_mBR1_ch02": "aist_new", "gBR_sFM_c01_d06_mBR4_ch20": "aist_new",
        "gHO_sFM_c01_d19_mHO0_ch01": "aist_new", "gKR_sFM_c01_d28_mKR0_ch01": "aist_new", "gBR_sFM_c01_d06_mBR4_ch18": "aist_jump",
        "gKR_sFM_c01_d30_mKR4_ch19": "aist_jump", "gWA_sFM_c01_d26_mWA4_ch12": "aist_jump"}
SET_DIRS = {"aist": ("aist_keypoints", "aist_gt"), "aist_new": ("aist_keypoints_new", "aist_gt_new"), "aist_jump": ("aist_keypoints_jump", "aist_gt_jump")}
OLD = {"aist": "aist_sel", "aist_new": "aist_new", "aist_jump": "aist_jump"}        # (0)과 비교할 기존 결과 (aist만 같은 상자)
CONFIGS = ["c0", "c1", "c2", "c3", "c4"]
KO = {"c0": "(0) 조각 없음", "c1": "(1) 조각", "c2": "(2) 조각 + 맞추기", "c3": "(3) (2) + S1", "c4": "(4) (2) + S2"}
KEYS = ["mpjpe_cam_all", "pa_mpjpe_all", "accel", "height_rmse_g0", "traj_rmse", "boundary_jump_cm", "offset_spread_mm",
        "bvh_rt_mean_mm", "bvh_rt_max_mm", "height_rmse_pp", "foot_slide"]
PAIRS = [("c1", "c2"), ("c2", "c3"), ("c2", "c4"), ("c0", "c2"), ("c0", "c3"), ("c0", "c4")]


def boundaries(z):
    if "chunk_of_frame" not in z.files:
        return []
    return (np.flatnonzero(np.diff(z["chunk_of_frame"].astype(int)) != 0) + 1).tolist()


def jump_at(z, frames):
    if not frames:
        return None
    J = z["joints_global"][:, 0].astype(np.float64)
    return float(max(np.linalg.norm(J[f] - J[f - 1]) for f in frames) * 100)


def eval_config(root, cfg, thr, bfr):
    """한 설정의 8시퀀스. bfr: 시퀀스 → 경계 프레임 (c0에서 쓸 c2의 경계)"""
    src = Path(root) / cfg
    tmp = gemx_mp33_dir(src)
    bvh_tmp = Path(tempfile.mkdtemp(prefix="ss_bvh_"))
    stash, per = {}, {}
    orig = hy.smplx_to_mp33
    try:
        for seq_c01, set_name in SEQS.items():
            kp_name, gt_name = SET_DIRS[set_name]
            kp_dir, gt_dir = DATA_DIR / kp_name / "fps30", DATA_DIR / gt_name
            seq = seq_c01.replace("_c01_", "_cAll_")
            npz = src / f"{seq_c01}.npz"
            z = np.load(npz, allow_pickle=True)
            kp = kp_dir / f"{seq}.npz"
            mp = postprocess.load_mediapipe(z, kp)
            final = postprocess.solve(z, mp, "c1")["world"]

            def extra(W, info, z=z, final=final, kp_dir=kp_dir, gt_dir=gt_dir, seq=seq):
                d = ev.load_sequence(seq, kp_dir, gt_dir)
                t = np.arange(d["frames"].min(), d["frames"].max() + 1)
                pos = np.clip(np.searchsorted(z["src_frames"], d["src_frames"][t]), 0, len(z["src_frames"]) - 1)
                assert len(pos) == len(W)
                stash["keep"] = info["keep"]
                return {"PP": final[pos]}

            hy.smplx_to_mp33, hy.EXTRA_WORLDS = (lambda J, names: J), extra
            r = hy.evaluate(seq, kp_dir, gt_dir, tmp, thr)
            d = ev.load_sequence(seq, kp_dir, gt_dir)                        # 이동 경로: s71과 같은 프레임 맞추기
            t = np.arange(d["frames"].min(), d["frames"].max() + 1)
            keep = stash.pop("keep")
            gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)[keep]
            det = np.isin(t, d["frames"])[keep]
            gt_path = (d["gt"][gi] / 100.0)[:, [ev.L_HIP, ev.R_HIP]].mean(1)[:, [0, 2]]
            zz = np.load(tmp / f"{seq_c01}.npz")
            pos = np.clip(np.searchsorted(zz["src_frames"], d["src_frames"][t]), 0, len(zz["src_frames"]) - 1)
            W0 = zz["joints_global"][pos].astype(np.float64)[keep]
            path = W0[:, hy.HIPS].mean(1)[:, [0, 2]]
            rep = postprocess.process(npz, bvh_tmp / cfg, kp, "c1", False, seq_c01, ())
            g0, ppv = r["variants"]["G0"], r["variants"]["PP"]
            bf = boundaries(z) or bfr.get(seq_c01, [])
            J = z["joints_global"][:, 0].astype(np.float64)
            step = np.linalg.norm(np.diff(J, axis=0), axis=1) * 100
            o = dict(n_eval=r["n_eval"], frames=int(len(z["src_frames"])), chunk_starts=z["chunk_starts"].tolist() if "chunk_starts" in z.files else None,
                     boundary_frames=bf, mpjpe_cam_all=g0["mpjpe_cam_all"], pa_mpjpe_all=g0["pa_mpjpe_all"], accel=g0["accel"],
                     height_rmse_g0=g0["height_rmse"], traj_rmse=s36.rigid2d_rmse(path[det], gt_path[det]) * 100,
                     boundary_jump_cm=jump_at(z, bf), pelvis_step_median_cm=float(np.median(step)), pelvis_step_p99_cm=float(np.percentile(step, 99)),
                     offset_spread_mm=rep["offset_spread_mm"], bvh_rt_mean_mm=rep["bvh_roundtrip_err_mean_mm"], bvh_rt_max_mm=rep["bvh_roundtrip_err_max_mm"],
                     height_rmse_pp=ppv["height_rmse"], foot_slide=ppv["foot_slide"], gt_slide=r["gt_slide"])
            if "chunk_scale_params" in z.files:
                cs, ci = z["chunk_scale_params"], z["chunk_identity_coeffs"]
                o["chunk_scale_range_max"] = float((cs.max(0) - cs.min(0)).max())
                o["chunk_identity_range_max"] = float((ci.max(0) - ci.min(0)).max())
                o["shared_shape"] = str(z["shared_shape"])
            for k in ("identity_coeffs", "scale_params"):                        # 이어 붙인 결과의 몸 크기 값이 프레임마다 얼마나 다른가
                x = z[f"global_{k}"]
                o[f"merged_{k}_range_max"] = float((x.max(0) - x.min(0)).max())
            per[seq_c01] = o
            print(f"[{cfg}] {seq_c01}: MPJPE {o['mpjpe_cam_all']:.1f}mm, 경로 {o['traj_rmse']:.1f}cm, 경계 {o['boundary_jump_cm'] if o['boundary_jump_cm'] is None else round(o['boundary_jump_cm'], 2)}cm, "
                  f"뼈 흔들림 {o['offset_spread_mm']:.2f}mm, 왕복 최대 {o['bvh_rt_max_mm']:.2f}mm", flush=True)
    finally:
        hy.smplx_to_mp33, hy.EXTRA_WORLDS = orig, None
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(bvh_tmp, ignore_errors=True)
    return per


def compare_joints(a, b):
    """두 npz의 카메라 좌표·세계 좌표 관절 차이 [mm] (평균, 최대)"""
    za, zb = np.load(a), np.load(b)
    out = {}
    for k in ("joints_incam", "joints_global"):
        if len(za[k]) != len(zb[k]):
            out[k] = None
            continue
        e = np.linalg.norm(za[k].astype(np.float64) - zb[k].astype(np.float64), axis=-1) * 1000
        out[k] = [float(e.mean()), float(e.max())]
    return out


def summarize(per):
    seqs = list(SEQS)
    col = lambda c, k: {s: per[c][s].get(k) for s in seqs}                  # noqa: E731
    mean = lambda dct: float(np.mean([v for v in dct.values() if v is not None])) if any(v is not None for v in dct.values()) else None  # noqa: E731
    out = dict(means={c: {k: mean(col(c, k)) for k in KEYS} for c in per},
               max={c: {k: (max(v for v in col(c, k).values() if v is not None) if any(v is not None for v in col(c, k).values()) else None)
                        for k in ("offset_spread_mm", "bvh_rt_max_mm", "boundary_jump_cm")} for c in per},
               paired={})
    for a, b in PAIRS:
        if a in per and b in per:
            out["paired"][f"{b}-{a}"] = {k: ev.paired(col(a, k), col(b, k)) for k in KEYS
                                        if all(v is not None for v in col(a, k).values()) and all(v is not None for v in col(b, k).values())}
    m, p = out["means"], out["paired"]
    v = {}
    if "c1" in m and "c2" in m:
        v["align_confirmed"] = all(m["c2"][k] < m["c1"][k] for k in ("height_rmse_g0", "traj_rmse", "boundary_jump_cm"))
    passes = {}
    for c in ("c3", "c4"):
        if c in per and "c2" in per:
            spread_ok = all(per[c][s]["offset_spread_mm"] < 1.0 for s in seqs)
            d = p[f"{c}-c2"]["mpjpe_cam_all"]["mean"]
            passes[c] = dict(spread_all_below_1mm=spread_ok, mpjpe_minus_c2=d, mpjpe_ok=d <= 1.0, passed=spread_ok and d <= 1.0)
    v["shared_shape"] = passes
    ok = [c for c in passes if passes[c]["passed"]]
    v["adopted"] = min(ok, key=lambda c: m[c]["mpjpe_cam_all"]) if ok else None
    out["verdict"] = v
    return out


def mads_eval(mads_root, runs):
    """태극권 6개, 카메라 C0. runs: 폴더 이름 (old = 저장소의 data/gemx_out/mads)"""
    import s50_mads_eval as s50
    names = [f"Taichi_S{i}" for i in range(1, 7)]
    res = {}
    for run in runs:
        tmp = Path(tempfile.mkdtemp(prefix="ss_mads_"))
        bvh_tmp = Path(tempfile.mkdtemp(prefix="ss_mads_bvh_"))
        try:
            shutil.copytree(DATA_DIR / "mads_gt", tmp / "mads_gt")
            shutil.copytree(DATA_DIR / "mads_keypoints" / "C0", tmp / "mads_keypoints" / "C0")
            shutil.copytree(DATA_DIR / "gvhmr_out" / "mads" / "C0", tmp / "gvhmr_out" / "mads" / "C0")
            src = DATA_DIR / "gemx_out" / "mads" / "C0" if run == "old" else Path(mads_root) / run
            (tmp / "gemx_out" / "mads" / "C0").mkdir(parents=True)
            for n in names:
                shutil.copy(src / f"{n}_C0.npz", tmp / "gemx_out" / "mads" / "C0" / f"{n}_C0.npz")
            orig = s50.DATA_DIR
            s50.DATA_DIR = tmp
            try:
                per = {}
                for n in names:
                    r, fr = s50.evaluate(n, 0)
                    for meth in ("gemx", "gemx_hc"):                          # s50.summarize 의 "all" 구간과 같은 평균
                        for key in ("mpjpe_cam", "pa_mpjpe"):
                            x = fr["err"][meth][key][fr["m"]]
                            r["methods"][meth][f"{key}_all"] = float(x[np.isfinite(x)].mean())
                    z = np.load(src / f"{n}_C0.npz", allow_pickle=True)
                    o = {meth: {k: r["methods"][meth].get(k) for k in ("mpjpe_cam_all", "pa_mpjpe_all", "accel", "height_rmse", "foot_slide")}
                         for meth in ("gemx", "gemx_hc")}
                    if "global_body_pose" in z.files:
                        rep = postprocess.process(src / f"{n}_C0.npz", bvh_tmp, None, "c1", False, n, ())
                        o.update(offset_spread_mm=rep["offset_spread_mm"], bvh_rt_max_mm=rep["bvh_roundtrip_err_max_mm"])
                    o.update(boundary_jump_cm=jump_at(z, boundaries(z)), chunk_starts=z["chunk_starts"].tolist() if "chunk_starts" in z.files else None,
                             aligned="chunk_align_yaw_deg" in z.files, shared_shape=str(z["shared_shape"]) if "shared_shape" in z.files else None)
                    per[n] = o
                    print(f"[mads {run}] {n}: MPJPE {o['gemx']['mpjpe_cam_all']:.1f}mm, 뼈 흔들림 {o.get('offset_spread_mm', float('nan')):.2f}mm, "
                          f"경계 {o['boundary_jump_cm']}", flush=True)
                res[run] = per
            finally:
                s50.DATA_DIR = orig
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(bvh_tmp, ignore_errors=True)
    summ = {}
    for run, per in res.items():
        summ[run] = {f"{meth}_{k}": float(np.mean([per[n][meth][k] for n in names if per[n][meth][k] is not None]))
                     for meth in ("gemx", "gemx_hc") for k in ("mpjpe_cam_all", "pa_mpjpe_all", "accel", "height_rmse", "foot_slide")}
        if all("offset_spread_mm" in per[n] for n in names):
            summ[run].update(offset_spread_mm=float(np.mean([per[n]["offset_spread_mm"] for n in names])),
                             offset_spread_mm_max=float(max(per[n]["offset_spread_mm"] for n in names)),
                             bvh_rt_max_mm=float(max(per[n]["bvh_rt_max_mm"] for n in names)))
    pairs = {}
    for a, b in zip(runs, runs[1:]):
        pairs[f"{b}-{a}"] = {f"{meth}_{k}": ev.paired({n: res[a][n][meth][k] for n in names}, {n: res[b][n][meth][k] for n in names})
                             for meth in ("gemx", "gemx_hc") for k in ("mpjpe_cam_all", "pa_mpjpe_all", "height_rmse", "foot_slide")}
    return dict(per_seq=res, means=summ, paired=pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="c0 ~ c4 결과 폴더가 있는 곳")
    ap.add_argument("--mads", default=None, help="MADS 결과 폴더가 있는 곳 (<mads>/<run>/Taichi_S*_C0.npz)")
    ap.add_argument("--mads-runs", nargs="*", default=["old", "c2", "c3"])
    a = ap.parse_args()
    out_path = RESULTS_DIR / "capture" / "mocap_shared_shape.json"
    out = json.load(open(out_path, encoding="utf-8")) if out_path.exists() else {}
    if a.root:
        thr_c = json.load(open(RESULTS_DIR / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]
        thr = dict(fast=thr_c["fast_ankle_speed_mps"], rot=thr_c["rot_yaw_rate_dps"])
        root = Path(a.root)
        per = {}
        for cfg in ["c2", "c1", "c3", "c4", "c0"]:
            bfr = {s: per["c2"][s]["boundary_frames"] for s in SEQS} if "c2" in per else {}
            per[cfg] = eval_config(root, cfg, thr, bfr)
        per = {c: per[c] for c in CONFIGS}
        checks = {}
        for s, set_name in SEQS.items():
            checks[s] = dict(c0_vs_existing=compare_joints(root / "c0" / f"{s}.npz", DATA_DIR / "gemx_out" / OLD[set_name] / f"{s}.npz"),
                             existing=OLD[set_name],
                             c1_vs_c2_incam=compare_joints(root / "c1" / f"{s}.npz", root / "c2" / f"{s}.npz")["joints_incam"],
                             c3_vs_c2=compare_joints(root / "c3" / f"{s}.npz", root / "c2" / f"{s}.npz"),
                             c4_vs_c2=compare_joints(root / "c4" / f"{s}.npz", root / "c2" / f"{s}.npz"))
        out.update(aist=dict(per_seq=per, checks=checks, summary=summarize(per), configs=KO))
        print(json.dumps(out["aist"]["summary"]["means"], indent=1, ensure_ascii=False))
        print(json.dumps(out["aist"]["summary"]["verdict"], indent=1, ensure_ascii=False))
    if a.mads:
        out["mads"] = mads_eval(a.mads, a.mads_runs)
        print(json.dumps(out["mads"]["means"], indent=1, ensure_ascii=False))
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
