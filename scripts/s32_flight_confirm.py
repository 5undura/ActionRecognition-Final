"""
[32단계] 공중 판정 규칙 (c)를 새 AIST++ 30시퀀스에서 한 번만 확인한다 (docs/mocap/mocap_flight_confirm.md)

실험 X(s26_flight_fix.py)에서 탐색으로 찾은 (c) "세계 좌표의 가장 낮은 발 점도 5cm 이상 올라가야 공중"을 주 규칙으로 미리 정했다.
규칙 none / c / N을 s26의 height_with_rule 그대로 s22 evaluate의 높이 복원(Ga2) 자리에 끼운다. s17, s22, s26, s28은 고치지 않는다.
  판단 1 (높이): 골반 높이 RMSE 시퀀스 짝 차이 c − none 의 95% 구간 상한 ≤ +0.2cm
  판단 2 (점프): 시퀀스별 평균 |추정 상승 − 정답 상승|의 짝 차이 c − N 의 95% 구간 상한 < 0 (점프 있는 시퀀스 8개 미만이면 보류)
부수 표: 새 세트의 MediaPipe / GVHMR / GEM-X / 각 + 높이 복원 숫자를 기존 30시퀀스 숫자와 나란히.

입력: data/aist_gt_new, data/aist_keypoints_new/fps30, data/gvhmr_out/aist_new, data/gemx_out/aist_new
출력: results/capture/flight_confirm.json, flight_confirm.md
사용: python s32_flight_confirm.py
"""
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

import s17_gt_eval as ev
import s22_hybrid as hy
from common import DATA_DIR, RESULTS_DIR
from s26_flight_fix import RISE_3D, height_with_rule
from s28_gemx_to_mediapipe import soma_names_to_mp33

RULES = ["none", "c", "N"]
PRIMARY = "c"
HEIGHT_MARGIN_CM = 0.2
MIN_JUMP_SEQS = 8


def gt_air_of(seq, kp_dir, gt_dir):
    """s26.gt_air_of 와 같은 계산을 폴더를 받아서 한다: 정답 공중 여부, 검출 여부, 정답 범위 안 프레임"""
    d = ev.load_sequence(seq, kp_dir, gt_dir)
    t = np.arange(d["frames"].min(), d["frames"].max() + 1)
    gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
    keep = gi < len(d["gt"])
    return ev.gt_signals(d)["air"][gi[keep]], np.isin(t, d["frames"])[keep], keep


def gemx_mp33_dir(src):
    """GEM-X npz를 MediaPipe 33관절로 바꾼 임시 폴더 (s29.height_check 와 같은 방법)"""
    tmp = Path(tempfile.mkdtemp(prefix="gemx_mp33_new_"))
    for p in sorted(src.glob("*.npz")):
        z = dict(np.load(p))
        names = z["joint_names"]
        z["joints_incam"] = soma_names_to_mp33(z["joints_incam"], names, y_down=True)
        z["joints_global"] = soma_names_to_mp33(z["joints_global"], names, y_down=False)
        z["joint_names"] = np.asarray([f"mp{i}" for i in range(33)])
        np.savez(tmp / p.name, **z)
    return tmp


def eval_estimator(seqs, kp_dir, gt_dir, hmr_dir, thr):
    """규칙마다 s22 evaluate를 돌린다. 반환: 시퀀스 → {default, none, c, N} 결과와 공중 판정 집계"""
    per = {s: {} for s in seqs}
    air = {r: dict(tp=0, n_air=0, n_pred=0) for r in RULES}
    gt_air = {s: gt_air_of(s, kp_dir, gt_dir) for s in seqs}
    for rule in [None] + RULES:
        calls = []

        def fn(seq3, img, fps, world, rule=rule):
            h, contact, _ = height_with_rule(seq3, img, fps, rule, world)
            calls.append(contact)
            return h

        hy.HEIGHT_FN = None if rule is None else fn
        for seq in seqs:
            calls.clear()
            r = hy.evaluate(seq, kp_dir, gt_dir, hmr_dir, thr)
            g0, v = r["variants"]["G0"], r["variants"]["Ga2"]
            lifts = np.asarray(v["jump_lift"]) * 100
            gl = np.asarray(r["gt_lift"]) * 100
            per[seq][rule or "default"] = dict(
                height_rmse=v["height_rmse"], mpjpe=v["mpjpe_cam_all"], pa=v["pa_mpjpe_all"], jump_lift_cm=lifts.tolist(),
                jump_abs_err_cm=(float(np.abs(lifts - gl).mean()) if len(gl) else None))
            per[seq]["gt_lift_cm"] = gl.tolist()
            per[seq]["G0"] = dict(height_rmse=g0["height_rmse"], mpjpe=g0["mpjpe_cam_all"], pa=g0["pa_mpjpe_all"], accel=g0["accel"])
            per[seq]["rot_resid_mm"] = r["rot_resid_mm"]
            if rule is not None:                                         # 불린 순서: Ga(MediaPipe 2D), Ga2(추정기 2D), Gabc
                a, det, keep = gt_air[seq]
                pred = ~calls[1][keep]
                air[rule]["tp"] += int((pred & a & det).sum())
                air[rule]["n_air"] += int((a & det).sum())
                air[rule]["n_pred"] += int((pred & det).sum())
        print(f"  규칙 {rule or '기본(HEIGHT_FN 없음)'} 끝")
    hy.HEIGHT_FN = None
    for r in RULES:
        a = air[r]
        a["recall"], a["precision"] = a["tp"] / max(a["n_air"], 1), a["tp"] / max(a["n_pred"], 1)
    return per, air


def summarize(per, air):
    seqs = list(per)
    col = lambda rule, k: {s: per[s][rule][k] for s in seqs}             # noqa: E731
    mean = lambda dct: float(np.mean([x for x in dct.values() if x is not None]))  # noqa: E731
    out = dict(n=len(seqs), rules={}, air=air)
    for r in RULES:
        errs = np.concatenate([np.asarray(per[s][r]["jump_lift_cm"]) - np.asarray(per[s]["gt_lift_cm"]) for s in seqs])
        out["rules"][r] = dict(height_rmse=mean(col(r, "height_rmse")), mpjpe=mean(col(r, "mpjpe")), pa=mean(col(r, "pa")),
                               jump_seq_mae_cm=mean(col(r, "jump_abs_err_cm")),
                               jump_mae_cm=float(np.abs(errs).mean()) if len(errs) else None,
                               jump_bias_cm=float(errs.mean()) if len(errs) else None)
    out["G0"] = {k: mean({s: per[s]["G0"][k] for s in seqs}) for k in ("height_rmse", "mpjpe", "pa", "accel")}
    out["n_jumps"] = sum(len(per[s]["gt_lift_cm"]) for s in seqs)
    out["n_jump_seqs"] = sum(1 for s in seqs if per[s]["gt_lift_cm"])
    out["none_equals_default"] = bool(max(abs(per[s]["none"]["height_rmse"] - per[s]["default"]["height_rmse"]) for s in seqs) < 1e-9)
    out["rot_resid_mm_max"] = float(max(per[s]["rot_resid_mm"] for s in seqs))
    h = ev.paired(col("none", "height_rmse"), col(PRIMARY, "height_rmse"))
    j = ev.paired({s: v for s, v in col("N", "jump_abs_err_cm").items() if v is not None},
                  {s: v for s, v in col(PRIMARY, "jump_abs_err_cm").items() if v is not None})
    jn = ev.paired({s: v for s, v in col("none", "jump_abs_err_cm").items() if v is not None},
                   {s: v for s, v in col(PRIMARY, "jump_abs_err_cm").items() if v is not None})
    out["c_minus_none_height"] = h
    out["c_minus_N_jump"] = j
    out["c_minus_none_jump"] = jn
    out["same_pose"] = {r: ev.paired(col("none", "mpjpe"), col(r, "mpjpe")) for r in RULES[1:]}
    pass_h = h["ci"][1] <= HEIGHT_MARGIN_CM
    if out["n_jump_seqs"] < MIN_JUMP_SEQS:
        pass_j = None
    else:
        pass_j = bool(j["ci"][1] < 0)
    out["verdict"] = dict(height_not_worse=bool(pass_h), jump_better_than_N=pass_j,
                          confirmed=(bool(pass_h and pass_j) if pass_j is not None else None))
    return out


def mediapipe_new(seqs, kp_dir, gt_dir):
    """새 세트의 MediaPipe: 자세는 원본(raw), 골반 높이와 공중 판정은 후처리(full). s17 evaluate_sequence 그대로"""
    per = {}
    for seq in seqs:
        d = ev.load_sequence(seq, kp_dir, gt_dir)
        out, frame, res = ev.evaluate_sequence(d)
        det = frame["det"]
        raw_fr, full_v = res["raw"][1], res["full"][0]
        per[seq] = dict(mpjpe=float(raw_fr["mpjpe_cam"][det].mean()), pa=float(raw_fr["pa_mpjpe"][det].mean()),
                        height_rmse=full_v["height_rmse"], fail=out["fail"], air_recall=full_v["air_recall"],
                        air_precision=full_v["air_precision"])
    return per


def old_numbers(res):
    g = json.load(open(res / "capture" / "gemx.json", encoding="utf-8"))
    hb = json.load(open(res / "capture" / "hybrid.json", encoding="utf-8"))["summary"]["means"]
    m = g["compare"]["means"]
    gh = g["height"]["means"]
    return {"MediaPipe": (m["mpjpe_cam_all"]["mediapipe"], m["pa_mpjpe_all"]["mediapipe"], m["height_rmse"]["mediapipe"]),
            "GVHMR": (hb["G0"]["mpjpe_cam_all"], hb["G0"]["pa_mpjpe_all"], hb["G0"]["height_rmse"]),
            "GEM-X": (gh["G0"]["mpjpe_cam_all"], gh["G0"]["pa_mpjpe_all"], gh["G0"]["height_rmse"]),
            "GVHMR + 높이 복원": (hb["Ga2"]["mpjpe_cam_all"], hb["Ga2"]["pa_mpjpe_all"], hb["Ga2"]["height_rmse"]),
            "GEM-X + 높이 복원": (gh["Ga2"]["mpjpe_cam_all"], gh["Ga2"]["pa_mpjpe_all"], gh["Ga2"]["height_rmse"])}


def f(x, nd=1):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def fd(p, nd=2):
    return f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}] (n={p['n']})"


def write_md(r, path):
    L = ["# 공중 판정 규칙 (c) 확인: 새 AIST++ 30시퀀스", "",
         f"계획: `docs/mocap/mocap_flight_confirm.md`. 주 규칙 (c) 기준값 {RISE_3D * 100:.0f}cm, 높이 허용 +{HEIGHT_MARGIN_CM}cm. "
         "숫자는 시퀀스 평균, 짝 차이는 시퀀스 단위 부트스트랩 95% 구간.", ""]
    for est, s in r["estimators"].items():
        L += [f"## {est} (시퀀스 {s['n']}개, 정답 점프 {s['n_jumps']}개 / 점프 있는 시퀀스 {s['n_jump_seqs']}개)", "",
              "| 규칙 | 골반 높이 RMSE [cm] | 점프 오차 시퀀스 평균 [cm] | 점프 오차 전체 [cm] | 점프 치우침 [cm] | 공중 재현율 | 공중 정밀도 | MPJPE [mm] | PA-MPJPE [mm] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for rule in RULES:
            q, a = s["rules"][rule], s["air"][rule]
            L.append(f"| {rule} | {f(q['height_rmse'], 2)} | {f(q['jump_seq_mae_cm'])} | {f(q['jump_mae_cm'])} | {f(q['jump_bias_cm'], 1)} | "
                     f"{a['recall']:.2f} | {a['precision']:.2f} | {f(q['mpjpe'])} | {f(q['pa'])} |")
        v = s["verdict"]
        L += ["", f"- 높이 c − none: {fd(s['c_minus_none_height'])} cm → 상한 ≤ +{HEIGHT_MARGIN_CM}: {'만족' if v['height_not_worse'] else '불만족'}",
              f"- 점프 오차 c − N: {fd(s['c_minus_N_jump'])} cm → 상한 < 0: "
              + ({True: "만족", False: "불만족", None: "보류 (점프 있는 시퀀스 부족)"}[v["jump_better_than_N"]]),
              f"- 참고 점프 오차 c − none: {fd(s['c_minus_none_jump'])} cm",
              f"- 판정: " + ({True: "(c) 확인됨", False: "(c) 확인 안 됨", None: "보류"}[v["confirmed"]]),
              f"- 확인: none 규칙과 원래 높이 복원이 같음 {s['none_equals_default']}, 자세 오차 차이 c − none {fd(s['same_pose']['c'], 3)} mm, "
              f"회전 확인 최대 {s['rot_resid_mm_max']:.3f}mm", ""]
    L += ["## 부수 표: 기존 30시퀀스와 새 30시퀀스", "",
          "| 방법 | MPJPE 기존 | MPJPE 새 | PA-MPJPE 기존 | PA-MPJPE 새 | 골반 높이 RMSE 기존 [cm] | 새 [cm] |", "|---|---|---|---|---|---|---|"]
    for name, (o, n) in r["side_table"].items():
        L.append(f"| {name} | {f(o[0])} | {f(n[0])} | {f(o[1])} | {f(n[1])} | {f(o[2], 2)} | {f(n[2], 2)} |")
    L += ["", f"- 순서 확인: {r['order_check']}", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def main():
    data, res = DATA_DIR, RESULTS_DIR
    kp_dir, gt_dir = data / "aist_keypoints_new" / "fps30", data / "aist_gt_new"
    thr_c = json.load(open(res / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]
    thr = dict(fast=thr_c["fast_ankle_speed_mps"], rot=thr_c["rot_yaw_rate_dps"])
    listed = (gt_dir / "subset.txt").read_text().split()
    dirs = {"GVHMR": data / "gvhmr_out" / "aist_new", "GEM-X": data / "gemx_out" / "aist_new"}
    excluded = {}
    for s in listed:
        npz = s.replace("_cAll_", "_c01_") + ".npz"
        if not (kp_dir / f"{s}.npz").exists():
            excluded[s] = "MediaPipe 키포인트 없음"
        elif len(ev.load_sequence(s, kp_dir, gt_dir)["frames"]) < 30:
            excluded[s] = "MediaPipe 검출 30프레임 미만"
        else:
            for est, d in dirs.items():
                if not (d / npz).exists():
                    excluded[s] = f"{est} 결과 없음"
    seqs = [s for s in listed if s not in excluded]
    print(f"평가 {len(seqs)}개, 뺀 것 {excluded}")
    t0 = time.time()
    r = dict(n_listed=len(listed), excluded=excluded, rise_3d_m=RISE_3D, height_margin_cm=HEIGHT_MARGIN_CM, estimators={}, per_seq={})

    print("[GVHMR]")
    per, air = eval_estimator(seqs, kp_dir, gt_dir, dirs["GVHMR"], thr)
    r["estimators"]["GVHMR"], r["per_seq"]["GVHMR"] = summarize(per, air), per

    print("[GEM-X]")
    tmp = gemx_mp33_dir(dirs["GEM-X"])
    orig = hy.smplx_to_mp33
    try:
        hy.smplx_to_mp33 = lambda J, names: J                            # 이미 33관절
        per, air = eval_estimator(seqs, kp_dir, gt_dir, tmp, thr)
    finally:
        hy.smplx_to_mp33 = orig
        shutil.rmtree(tmp, ignore_errors=True)
    r["estimators"]["GEM-X"], r["per_seq"]["GEM-X"] = summarize(per, air), per

    print("[MediaPipe]")
    mp = mediapipe_new(seqs, kp_dir, gt_dir)
    r["per_seq"]["MediaPipe"] = mp
    mm = lambda k: float(np.mean([mp[s][k] for s in seqs]))              # noqa: E731
    gv, gx = r["estimators"]["GVHMR"], r["estimators"]["GEM-X"]
    new = {"MediaPipe": (mm("mpjpe"), mm("pa"), mm("height_rmse")),
           "GVHMR": (gv["G0"]["mpjpe"], gv["G0"]["pa"], gv["G0"]["height_rmse"]),
           "GEM-X": (gx["G0"]["mpjpe"], gx["G0"]["pa"], gx["G0"]["height_rmse"]),
           "GVHMR + 높이 복원": (gv["rules"]["none"]["mpjpe"], gv["rules"]["none"]["pa"], gv["rules"]["none"]["height_rmse"]),
           "GEM-X + 높이 복원": (gx["rules"]["none"]["mpjpe"], gx["rules"]["none"]["pa"], gx["rules"]["none"]["height_rmse"])}
    old = old_numbers(res)
    r["side_table"] = {k: (old[k], new[k]) for k in new}
    r["mediapipe_air"] = dict(recall=mm("air_recall"), precision=mm("air_precision"))
    checks = []
    for i, tag in ((0, "MPJPE"), (1, "PA-MPJPE")):
        o = [old[k][i] for k in ("GEM-X", "GVHMR", "MediaPipe")]
        n = [new[k][i] for k in ("GEM-X", "GVHMR", "MediaPipe")]
        checks.append(f"{tag} GEM-X < GVHMR < MediaPipe 기존 {o[0] < o[1] < o[2]}, 새 {n[0] < n[1] < n[2]}")
    for k in ("GVHMR", "GEM-X"):
        checks.append(f"{k} 높이 복원으로 높이 좋아짐 기존 {old[k + ' + 높이 복원'][2] < old[k][2]}, 새 {new[k + ' + 높이 복원'][2] < new[k][2]}")
    r["order_check"] = "; ".join(checks)
    r["seconds"] = time.time() - t0
    out = res / "capture" / "flight_confirm.json"
    json.dump(r, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(r, res / "capture" / "flight_confirm.md")
    print(Path(res / "capture" / "flight_confirm.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
