"""
[85단계] 긴 영상에서 골반 수평 경로가 흘러가는 정도를 잰다 (docs/mocap_drift.md)

stage0: 지금 파이프라인(mocap/postprocess.solve, 규칙 ce, C1F1)의 골반 경로 오차를 단계마다 잰다. GPU 필요 없음.
  세트: AIST++ 처음 30(aist), 새 30(aist_new), 점프 20(aist_jump). 30초 넘는 8개는 docs/mocap_shared_shape.md 목록.
  단계: raw (GEM-X 세계 좌표 그대로), ce (높이 복원 뒤, 수평은 raw와 같음), c1f1 (디딘 발 고정 뒤 = 지금 결과)
  지표 (골반 = 엉덩이 둘 가운데, 수평 x·z, 평가 프레임은 s81.evaluate와 같음)
    (가) traj_rmse     전체를 회전·이동으로 한 번 맞춘 RMSE (s36.rigid2d_rmse) [cm]
    (나) drift         처음 5초 프레임만으로 회전·이동을 맞추고 전체에 적용한 오차. 10·20·30초 시점(앞뒤 0.5초 평균)과 끝(마지막 1초 평균) [cm]
    depth_rmse, lateral_rmse  (가)의 남은 오차를 정답 카메라 광축의 수평 방향(깊이)과 그에 수직인 방향(옆)으로 나눈 RMSE [cm]
출력: results/capture/mocap_drift.json (stage0 항목)
사용: python s85_drift_eval.py stage0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import s17_gt_eval as ev
import s22_hybrid as hy
from common import DATA_DIR, RESULTS_DIR

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mocap"))
import postprocess  # noqa: E402

SETS = dict(aist=("aist_keypoints", "aist_gt", "aist"), aist_new=("aist_keypoints_new", "aist_gt_new", "aist_new"),
            aist_jump=("aist_keypoints_jump", "aist_gt_jump", "aist_jump"))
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


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stage0")
    a = ap.parse_args()
    if a.cmd == "stage0":
        stage0()


if __name__ == "__main__":
    main()
