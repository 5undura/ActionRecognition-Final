"""
[추가 실험 X] 높이 복원이 한 발이 바닥에 있는데도 '공중'으로 잘못 보는 것을 고친다

문제 (실험 B·K에서 발견): motion_post.detect_contact 는 화면에서 가장 낮은 발 점이 바닥선보다 위에 있으면 공중으로 본다.
  사람이 카메라에서 멀어지는 쪽으로 디디면 원근 때문에 디딘 발이 화면에서 위로 올라가 공중으로 잘못 판정되고,
  그 구간에서는 화면에서 잰 높이를 써서 골반이 크게 뜬다 (뛰지 않는 발차기 영상에서 +40~183cm).
  계획과 결과: docs/mocap/mocap_extension.md 의 X

motion_post.py 는 고치지 않는다 (자매 저장소와 같은 파일). 여기서 detect_contact 의 결과를 받아 고친 뒤 motion_post.height 에 넘긴다.

규칙 (기준 none = 지금의 높이 복원, 한 번에 하나만 더함)
  a  [주 규칙] 발 점마다 멈춤 판정: 뒤꿈치·발끝 네 점 각각의 화면 속 속도(다리 길이/초)가 0.5 미만인 상태가 0.15초 이상이면
     그 점은 바닥에 붙어 있다 → 네 점 중 하나라도 그러면 닿음. (기준값은 motion_post 의 멈춤 판정과 같은 값)
  b  물리 상한: 공중 구간(길이 T)에서 골반이 구간 앞뒤보다 g·T²/8 + 10cm 넘게 뜨거나 10cm 넘게 내려가면 닿음으로 바꿈
  c  3D도 떠야 함: 세계 좌표에서 가장 낮은 발 점이 구간 앞뒤보다 5cm 이상 올라갈 때만 공중
  ab a 다음 b.   N  공중 판정을 쓰지 않음 (낮은 발을 늘 바닥에. 참고용)
  ce c 다음, 공중 구간의 2D-3D 기준을 구간 앞뒤로 잇기 (사후, results/capture/mocap_height_step.md, mocap/postprocess.py가 씀).
     motion_post.height는 공중 프레임의 화면 높이에서 영상 전체 닿은 프레임의 2D-3D 차이(bias, 중앙값 하나)를 빼는데,
     이 차이가 영상 안에서 10~30cm 출렁여서 공중으로 들어가고 나오는 프레임에서 골반이 수십 cm 건너뛰었다.
     ce는 구간 [s, e]마다 bias 대신 s-1과 e+1(닿은 프레임)의 2D-3D 차이를 직선으로 이은 값을 뺀다 (edge_bias).
     공중 판정과 닿은 프레임의 높이는 c와 같다. RULES에는 넣지 않았다 (이 파일의 평가 결과는 그대로).

평가 (세 가지)
  1. 가라테 마커 정답 29개 (s27과 같은 설정)   2. AIST++ 30시퀀스 (s22의 Ga2 자리에 규칙을 끼움)   3. 정답 없는 발차기 영상 (학습·검증 23 + test 9 = 32개)

사용: python s26_flight_fix.py        # → results/capture/flight_fix.json, flight_fix.md
"""
import json
import warnings
from pathlib import Path

import numpy as np

import motion_post as pp
import s17_gt_eval as ev
import s22_hybrid as hy
import s27_kick_gt_height as kg
from common import DATA_DIR, RESULTS_DIR
from s25_export_bvh import gvhmr_inputs

RULES = ["none", "a", "b", "c", "ab", "N"]
PRIMARY = "a"
HIPS = [pp.L_HIP, pp.R_HIP]
STILL_SPEED, STILL_SEC = 0.5, 0.15        # motion_post.detect_contact 의 멈춤 판정과 같은 값
PHYS_MARGIN, RISE_3D = 0.10, 0.05         # (b) 여유 10cm, (c) 5cm


def planted(img_s, leg_px, fps):
    """발 점(뒤꿈치·발끝 좌우) 중 하나라도 화면에서 0.15초 이상 멈춰 있는 프레임"""
    out = np.zeros(len(img_s), bool)
    for p in pp.FOOT:
        v = np.linalg.norm(np.gradient(img_s[:, p, :2], axis=0), axis=1) * fps / leg_px
        still = v < STILL_SPEED
        for s, e in pp.runs_of(still):
            if e - s + 1 < int(STILL_SEC * fps):
                still[s:e + 1] = False
        out |= still
    return out


def run_base(x, s, e):
    """구간 [s, e] 바로 앞뒤 값의 평균 (motion_post.height 의 base 와 같은 정의)"""
    return np.mean([x[i] for i in (s - 1, e + 1) if 0 <= i < len(x)])


def edge_bias(seq, img_s, contact, fps, ground_px):
    """규칙 ce: motion_post.height와 같은 닿은 프레임 높이와 화면 높이를 쓰되, 공중 구간마다 2D-3D 기준을 구간 앞뒤 닿은 프레임 값의 직선으로.
    반환: motion_post.height와 같은 (out, flights, mpp)"""
    off = -seq[:, pp.FOOT, 1].min(1)                                   # 닿은 프레임: 가장 낮은 발을 y=0에 (motion_post.height와 같음)
    leg_w = np.linalg.norm(seq[:, HIPS, :2] - seq[:, [pp.L_ANKLE, pp.R_ANKLE], :2], axis=2).mean(1)
    leg_p = np.linalg.norm(img_s[:, HIPS] - img_s[:, [pp.L_ANKLE, pp.R_ANKLE]], axis=2).mean(1)
    mpp = float(np.median(leg_w[contact] / leg_p[contact]))
    h2d = (np.asarray(ground_px) - img_s[:, HIPS, 1].mean(1)) * mpp      # 화면으로 잰 엉덩이 높이
    r = h2d - off                                                      # 프레임마다 2D-3D 차이 (닿은 프레임 값만 씀)
    T = len(off)
    flights = []
    for s, e in pp.runs_of(~contact):
        ends = [i for i in (s - 1, e + 1) if 0 <= i < T]
        if not ends:                                                   # 전부 공중이면 기준이 없다 (닿은 프레임이 없어 mpp도 없음)
            continue
        off[s:e + 1] = h2d[s:e + 1] - np.interp(np.arange(s, e + 1), ends, r[ends])
        n, base = e - s + 1, run_base(off, s, e)
        t_air = (n + 1) / fps
        flights.append(dict(start=int(s), end=int(e), frames=int(n), seconds=round(t_air, 3),
                            peak_lift_m=round(float(off[s:e + 1].max() - base), 3),
                            physics_peak_m=round(pp.G * t_air ** 2 / 8, 3), parabola_resid_cm=None))
    out = seq.copy()
    out[:, :, 1] += off[:, None]
    return out, flights, mpp


def height_with_rule(seq, img, fps, rule=PRIMARY, world=None):
    """seq: 카메라 방향의 엉덩이 중심 3D (T,33,3), img: 화면 좌표 (T,33,2), world: (c, ce)에서 쓰는 세계 좌표 (T,33,3)
    반환: 프레임별 골반 높이 [m], 닿음 여부, 공중 구간 목록"""
    pp.CONTACT.update(window_s=3.0, fps=fps, tol=0.04)                # s22와 같은 설정 (실제 영상 모드, 바닥선 3초 창)
    img_s = pp.smooth(pp.hampel(img, floor=2.0)[0], fps)
    contact, ground_px, leg_px = pp.detect_contact(img_s)
    contact = contact.copy()
    if rule == "N":
        contact[:] = True
    if rule in ("a", "ab"):
        contact |= planted(img_s, leg_px, fps)
        for s, e in pp.runs_of(~contact):                             # 짧게 남은 공중은 잡음 (기존 규칙과 같은 0.15초)
            if e - s + 1 < max(3, int(round(0.15 * fps))):
                contact[s:e + 1] = True
    if rule in ("c", "ce"):
        low = world[:, pp.FOOT, 1].min(1)
        for s, e in pp.runs_of(~contact):
            if low[s:e + 1].max() - run_base(low, s, e) < RISE_3D:
                contact[s:e + 1] = True
    if rule == "ce":
        out, flights, _ = edge_bias(seq, img_s, contact, fps, ground_px)
        return out[:, HIPS, 1].mean(1), contact, flights
    out, flights, _ = pp.height(seq, img_s, contact, fps, ground_px)
    if rule in ("b", "ab"):
        for _ in range(10):                                           # 구간을 닿음으로 바꾸면 높이가 달라지므로 다시 계산
            h, changed = out[:, HIPS, 1].mean(1), False
            for s, e in pp.runs_of(~contact):
                dev = h[s:e + 1] - run_base(h, s, e)
                if dev.max() > pp.G * ((e - s + 2) / fps) ** 2 / 8 + PHYS_MARGIN or dev.min() < -PHYS_MARGIN:
                    contact[s:e + 1], changed = True, True
            if not changed:
                break
            out, flights, _ = pp.height(seq, img_s, contact, fps, ground_px)
    return out[:, HIPS, 1].mean(1), contact, flights


# ------------------------------------------------------------------ 1. 가라테 정답
def eval_karate(rule):
    rng = np.random.default_rng(0)                                    # s27과 같은 시드 → K1의 잡음이 규칙마다 같다
    fn = None if rule == "none" else (lambda seq, img, fps, world: height_with_rule(seq, img, fps, rule, world)[:2])
    rows = [kg.evaluate(f, rng, fn) for f in sorted((kg.GT_DIR / "c3d").glob("*.c3d"))]
    out = dict(n=len(rows))
    for k in ("K0", "K1"):
        worse = np.array([r[k]["height_rmse"] - r["base"]["height_rmse"] for r in rows])
        out[k] = dict(rmse=float(np.mean([r[k]["height_rmse"] for r in rows])), rmse_max=float(max(r[k]["height_rmse"] for r in rows)),
                      minus_base=float(worse.mean()), minus_base_max=float(worse.max()), n_worse_05=int((worse > 0.5).sum()),
                      false_air_frames=int(sum(r[k]["false_air_frames"] for r in rows)),
                      seqs_false_air=int(sum(r[k]["false_air_frames"] > 0 for r in rows)),
                      per_seq={r["file"]: r[k]["height_rmse"] for r in rows})
    out["base"] = float(np.mean([r["base"]["height_rmse"] for r in rows]))
    return out


# ------------------------------------------------------------------ 2. AIST++
def gt_air_of(seq, data):
    """s22.evaluate 와 같은 프레임 맞추기로 정답의 공중 여부와 검출 여부를 구한다"""
    d = ev.load_sequence(seq, data / "aist_keypoints" / "fps30", data / "aist_gt")
    t = np.arange(d["frames"].min(), d["frames"].max() + 1)
    gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
    keep = gi < len(d["gt"])
    return ev.gt_signals(d)["air"][gi[keep]], np.isin(t, d["frames"])[keep], keep


def eval_aist(rule, data, thr):
    calls = []

    def fn(seq, img, fps, world):
        h, contact, _ = height_with_rule(seq, img, fps, rule, world)
        calls.append(contact)
        return h

    hy.HEIGHT_FN = None if rule == "none" else fn
    per, tp, n_air, n_pred, fp = {}, 0, 0, 0, 0
    for seq in (data / "aist_gt" / "subset.txt").read_text().split():
        calls.clear()
        r = hy.evaluate(seq, data / "aist_keypoints" / "fps30", data / "aist_gt", data / "gvhmr_out" / "aist", thr)
        v = r["variants"]["Ga2"]
        per[seq] = dict(height_rmse=v["height_rmse"], mpjpe=v["mpjpe_cam_all"], pa=v["pa_mpjpe_all"], jump_lift=v["jump_lift"],
                        gt_lift=r["gt_lift"], g0_height_rmse=r["variants"]["G0"]["height_rmse"])
        if rule != "none":                                            # 불린 순서: Ga(MediaPipe 2D), Ga2(GVHMR 2D), Gabc
            air, det, keep = gt_air_of(seq, data)
            pred = ~calls[1][keep]
            tp, n_air, n_pred, fp = tp + int((pred & air & det).sum()), n_air + int((air & det).sum()), n_pred + int((pred & det).sum()), fp + int((pred & ~air & det).sum())
    hy.HEIGHT_FN = None
    err = np.array([p - g for s in per.values() for p, g in zip(s["jump_lift"], s["gt_lift"])]) * 100
    out = dict(height_rmse=float(np.mean([s["height_rmse"] for s in per.values()])), mpjpe=float(np.mean([s["mpjpe"] for s in per.values()])),
               pa=float(np.mean([s["pa"] for s in per.values()])), g0_height_rmse=float(np.mean([s["g0_height_rmse"] for s in per.values()])),
               jump_mae_cm=float(np.abs(err).mean()), jump_bias_cm=float(err.mean()), n_jumps=len(err), per_seq=per)
    if rule != "none":
        out.update(air_gt_frames=n_air, air_pred_frames=n_pred, air_recall=tp / max(n_air, 1), air_false_frames=fp)
    return out


def aist_air_none(data):
    """고치기 전(none)의 공중 판정 재현율: s22를 거치지 않고 같은 입력으로 직접 계산"""
    tp = n_air = n_pred = fp = 0
    for seq in (data / "aist_gt" / "subset.txt").read_text().split():
        d = ev.load_sequence(seq, data / "aist_keypoints" / "fps30", data / "aist_gt")
        z = np.load(data / "gvhmr_out" / "aist" / (seq.replace("_cAll_", "_c01_") + ".npz"))
        t = np.arange(d["frames"].min(), d["frames"].max() + 1)
        pos = np.searchsorted(z["src_frames"], d["src_frames"][t])
        s3, img, fps, W = gvhmr_inputs(z)
        _, contact, _ = height_with_rule(s3[pos], img[pos], d["fps"], "none", W[pos])
        air, det, keep = gt_air_of(seq, data)
        pred = ~contact[keep]
        tp, n_air, n_pred, fp = tp + int((pred & air & det).sum()), n_air + int((air & det).sum()), n_pred + int((pred & det).sum()), fp + int((pred & ~air & det).sum())
    return dict(air_gt_frames=n_air, air_pred_frames=n_pred, air_recall=tp / max(n_air, 1), air_false_frames=fp)


# ------------------------------------------------------------------ 3. 정답 없는 발차기 영상
def eval_kicks(rule, data):
    rows = []
    for src in sorted(p for sp in ("train", "test", "test2") for p in (data / "gvhmr_out" / sp).rglob("*.npz")):
        z = np.load(src)
        seq, img, fps, W = gvhmr_inputs(z)
        h, contact, flights = height_with_rule(seq, img, fps, rule, W)
        shift = (h - W[:, HIPS, 1].mean(1)) * 100
        rows.append(dict(video=f"{src.parent.parent.name}/{src.parent.name}/{src.stem}", cls=src.parent.name, frames=len(h),
                         air_frames=int((~contact).sum()), n_flights=len(flights),
                         max_lift_cm=max([f["peak_lift_m"] * 100 for f in flights], default=0.0),
                         flight_lifts_cm=[round(f["peak_lift_m"] * 100, 1) for f in flights],
                         shift_cm=[float(shift.min()), float(shift.max())]))
    return rows


# ------------------------------------------------------------------ 정리
def write_md(res, path):
    k, a, v = res["karate"], res["aist"], res["kicks"]
    L = ["# 공중 판정 고치기 (s26_flight_fix.py)", "", f"주 규칙은 {PRIMARY}. 나머지는 탐색. none은 고치기 전.", "",
         "## 1. 가라테 마커 정답 29개 (골반 높이 RMSE [cm], 시퀀스 평균. 기준 = 낮은 발을 늘 바닥에 "
         f"{k['none']['base']:.2f}cm)", "",
         "| 규칙 | K0 | K0 최대 | 기준보다 0.5cm 넘게 나쁜 시퀀스 K0 | 잘못 공중 프레임 K0 (시퀀스) | K1 | K1 최대 | 0.5cm 넘게 나쁜 시퀀스 K1 | 잘못 공중 K1 (시퀀스) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in RULES:
        x, y = k[r]["K0"], k[r]["K1"]
        L.append(f"| {r} | {x['rmse']:.2f} | {x['rmse_max']:.2f} | {x['n_worse_05']} | {x['false_air_frames']} ({x['seqs_false_air']}) | "
                 f"{y['rmse']:.2f} | {y['rmse_max']:.2f} | {y['n_worse_05']} | {y['false_air_frames']} ({y['seqs_false_air']}) |")
    L += ["", f"## 2. AIST++ 30시퀀스 (Ga2 자리. GVHMR 단독 골반 높이 RMSE {a['none']['g0_height_rmse']:.2f}cm)", "",
          "| 규칙 | 골반 높이 RMSE [cm] | none과의 짝 차이 [95% 구간] (낮아진 시퀀스) | MPJPE | PA-MPJPE | 점프 19개 높이 오차 평균 절대값 [cm] | 치우침 [cm] | 공중 재현율 | 공중으로 본 프레임 | 그중 정답은 닿음 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in RULES:
        x = a[r]
        d = res["aist_minus_none"].get(r)
        ds = "" if d is None else f"{d['mean']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] ({d['n_lower']}/{d['n']})"
        L.append(f"| {r} | {x['height_rmse']:.2f} | {ds} | {x['mpjpe']:.1f} | {x['pa']:.1f} | {x['jump_mae_cm']:.1f} | {x['jump_bias_cm']:+.1f} | "
                 f"{x['air_recall']:.2f} ({x['air_gt_frames']}프레임 중) | {x['air_pred_frames']} | {x['air_false_frames']} |")
    L += ["", "## 3. 정답 없는 발차기 영상 (학습·검증 23 + test 9 = 32개)", "",
          "| 규칙 | 앞차기·돌려차기 중 위로 30cm 넘게 옮긴 영상 | 돌개차기 9개 중 공중 구간이 있는 영상 | 돌개차기 공중 구간 수 | 전체 공중 프레임 |", "|---|---|---|---|---|"]
    for r in RULES:
        rows = v[r]
        nt = [x for x in rows if x["cls"] != "tornado_kick"]
        to = [x for x in rows if x["cls"] == "tornado_kick"]
        bad = [x["video"].split("/")[-1][:11] for x in nt if x["shift_cm"][1] > 30]
        L.append(f"| {r} | {len(bad)} {('(' + ', '.join(bad) + ')') if bad else ''} | {sum(x['n_flights'] > 0 for x in to)} | "
                 f"{sum(x['n_flights'] for x in to)} | {sum(x['air_frames'] for x in rows)} |")
    L += ["", f"### 영상별 (none → {PRIMARY})", "", "| 영상 | 프레임 | 공중 프레임 | 공중 구간 수 | 구간별 뜬 높이 [cm] | 골반을 옮긴 범위 [cm] |", "|---|---|---|---|---|---|"]
    for x, y in zip(v["none"], v[PRIMARY]):
        L.append(f"| {x['video']} | {x['frames']} | {x['air_frames']} → {y['air_frames']} | {x['n_flights']} → {y['n_flights']} | "
                 f"{x['flight_lifts_cm']} → {y['flight_lifts_cm']} | {x['shift_cm'][0]:+.0f} ~ {x['shift_cm'][1]:+.0f} → {y['shift_cm'][0]:+.0f} ~ {y['shift_cm'][1]:+.0f} |")
    Path(path).write_text("\n".join(L) + "\n")


def main():
    warnings.filterwarnings("ignore")
    data, res_dir = DATA_DIR, RESULTS_DIR / "capture"
    thr_c = json.load(open(res_dir / "aist_fps30.json", encoding="utf-8"))["thresholds"]
    thr = dict(fast=thr_c["fast_ankle_speed_mps"], rot=thr_c["rot_yaw_rate_dps"])
    res = dict(primary=PRIMARY, karate={}, aist={}, kicks={}, aist_minus_none={})
    for r in RULES:
        res["karate"][r] = eval_karate(r)
        res["aist"][r] = eval_aist(r, data, thr)
        res["kicks"][r] = eval_kicks(r, data)
        print(f"[{r}] 가라테 K0 {res['karate'][r]['K0']['rmse']:.2f} (0.5cm 넘게 나쁜 {res['karate'][r]['K0']['n_worse_05']}), "
              f"AIST 높이 {res['aist'][r]['height_rmse']:.2f}cm 점프 MAE {res['aist'][r]['jump_mae_cm']:.1f}cm")
    res["aist"]["none"].update(aist_air_none(data))
    base = {s: v["height_rmse"] for s, v in res["aist"]["none"]["per_seq"].items()}
    for r in RULES[1:]:
        res["aist_minus_none"][r] = ev.paired(base, {s: v["height_rmse"] for s, v in res["aist"][r]["per_seq"].items()})
    json.dump(res, open(res_dir / "flight_fix.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(res, res_dir / "flight_fix.md")
    print("저장:", res_dir / "flight_fix.md")


if __name__ == "__main__":
    main()
