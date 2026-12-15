"""
[29단계] GEM-X를 MediaPipe·GVHMR과 시퀀스 짝으로 비교하고, 높이 복원(G0 → Ga2)을 GEM-X에 붙여 본다 (docs/mocap/mocap_gemx.md)

입력
  results/capture/aist_fps30.json        s17 --hmr gvhmr 결과 (MediaPipe 원본 raw, GVHMR)
  results/capture/aist_fps30_gemx.json   s17 --hmr gemx 결과 (MediaPipe 원본 raw, GEM-X. s17 안에서는 변수 이름이 'gvhmr'로 남아 있음)
  data/gemx_out/aist/*.npz, log.csv      colab/gemx_batch.py 결과 (관절, 처리 시간, 피크 VRAM)
  results/capture/hybrid.json            실험 G의 GVHMR 높이 복원 결과 (참고로 옆에 적기만)

1. 추정기 비교: s17이 시퀀스마다 계산한 지표로 GEM-X − MediaPipe 원본, GEM-X − GVHMR의 짝 차이와 부트스트랩 95% 구간(s17의 paired).
2. 높이 복원: s22_hybrid.py의 evaluate를 그대로 부르되, 관절 대응만 SOMA용으로 바꾼다.
   s22는 npz에서 SMPL-X 관절을 MediaPipe 33관절로 바꾸므로, GEM-X 관절을 미리 33관절로 바꾼 npz를 임시 폴더에 만들고
   s22의 관절 변환 함수를 '그대로 돌려주기'로 바꿔 끼운다. s22의 기본 동작(GVHMR)은 바뀌지 않는다.
   보고하는 것은 G0(GEM-X 단독)과 Ga2(GEM-X 자신의 관절을 화면에 투영한 2D로 높이 복원)뿐이다.
출력: results/capture/gemx.json, gemx.md
사용: python s29_gemx_eval.py
"""
import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import s17_gt_eval as ev
import s22_hybrid as hy
from common import DATA_DIR, RESULTS_DIR
from s28_gemx_to_mediapipe import soma_names_to_mp33

KEYS = ["mpjpe_cam_all", "mpjpe_cam_fast", "mpjpe_cam_rot", "pa_mpjpe_all", "accel", "height_rmse"]
KO = {"mpjpe_cam_all": "MPJPE [mm]", "mpjpe_cam_fast": "MPJPE fast [mm]", "mpjpe_cam_rot": "MPJPE rot [mm]",
      "pa_mpjpe_all": "PA-MPJPE [mm]", "accel": "가속도 오차 [m/s²]", "height_rmse": "골반 높이 RMSE [cm]"}


def col(r, var, key, seqs):
    return {s: r["per_seq"][s]["variants"].get(var, {}).get(key) for s in seqs}


def mean(d):
    x = [v for v in d.values() if v is not None]
    return float(np.mean(x)) if x else None


def compare(r_gv, r_gx):
    seqs = [s for s in r_gx["per_seq"] if "gvhmr" in r_gx["per_seq"][s]["variants"] and "gvhmr" in r_gv["per_seq"].get(s, {}).get("variants", {})]
    out = dict(n=len(seqs), means={}, gemx_minus_mp={}, gemx_minus_gvhmr={})
    for k in KEYS:
        mp, gv, gx = col(r_gx, "raw", k, seqs), col(r_gv, "gvhmr", k, seqs), col(r_gx, "gvhmr", k, seqs)
        if k == "height_rmse":                                       # 원본 MediaPipe에는 세계 높이가 없어서 후처리(full)와 비교
            mp = col(r_gx, "full", k, seqs)
        out["means"][k] = dict(mediapipe=mean(mp), gvhmr=mean(gv), gemx=mean(gx))
        out["gemx_minus_mp"][k] = ev.paired(mp, gx)
        out["gemx_minus_gvhmr"][k] = ev.paired(gv, gx)
    # 확인: 두 json의 MediaPipe 원본 숫자가 같은지 (같은 데이터·같은 코드여야 함)
    out["mp_same"] = all(abs(r_gv["per_seq"][s]["variants"]["raw"]["mpjpe_cam_all"] - r_gx["per_seq"][s]["variants"]["raw"]["mpjpe_cam_all"]) < 1e-9 for s in seqs)
    out["axis_corr"] = r_gx["summary"]["all"]["hmr"]["axis_corr"]
    out["n_missing"] = r_gx["summary"]["all"]["hmr"]["n_missing"]
    return out


def height_check(data, res, thr):
    """s22 evaluate를 GEM-X에 적용. 반환: 시퀀스별 G0·Ga2 결과"""
    src = data / "gemx_out" / "aist"
    tmp = Path(tempfile.mkdtemp(prefix="gemx_mp33_"))
    try:
        for p in sorted(src.glob("*.npz")):
            z = dict(np.load(p))
            names = z["joint_names"]
            z["joints_incam"] = soma_names_to_mp33(z["joints_incam"], names, y_down=True)
            z["joints_global"] = soma_names_to_mp33(z["joints_global"], names, y_down=False)
            z["joint_names"] = np.asarray([f"mp{i}" for i in range(33)])
            np.savez(tmp / p.name, **z)
        hy.smplx_to_mp33 = lambda J, names: J                           # 이미 33관절이라 그대로
        per_seq = {}
        for seq in (data / "aist_gt" / "subset.txt").read_text().split():
            o = hy.evaluate(seq, data / "aist_keypoints" / "fps30", data / "aist_gt", tmp, thr)
            o["variants"] = {k: v for k, v in o["variants"].items() if k in ("G0", "Ga2")}
            per_seq[seq] = o
            v = o["variants"]
            print(f"[높이] {seq}: G0 {v['G0']['height_rmse']:.2f} → Ga2 {v['Ga2']['height_rmse']:.2f} cm, 확인 {o['rot_resid_mm']:.3f}mm")
        return per_seq
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    a = ap.parse_args()
    data, res = Path(a.data_dir), Path(a.results_dir)
    load = lambda name: json.load(open(res / "capture" / name, encoding="utf-8"))   # noqa: E731
    r_gv, r_gx = load("aist_fps30.json"), load("aist_fps30_gemx.json")
    cmp_ = compare(r_gv, r_gx)

    thr = dict(fast=r_gv["thresholds"]["fast_ankle_speed_mps"], rot=r_gv["thresholds"]["rot_yaw_rate_dps"])
    hs = height_check(data, res, thr)
    seqs = list(hs)
    hcol = lambda var, key: {s: hs[s]["variants"][var].get(key) for s in seqs}   # noqa: E731
    hk = ["height_rmse", "mpjpe_cam_all", "pa_mpjpe_all", "accel"]
    height = dict(n=len(seqs), means={v: {k: mean(hcol(v, k)) for k in hk} for v in ("G0", "Ga2")},
                  ga2_minus_g0={k: ev.paired(hcol("G0", k), hcol("Ga2", k)) for k in hk},
                  rot_resid_mm_max=float(max(hs[s]["rot_resid_mm"] for s in seqs)))
    hyb = load("hybrid.json")["summary"]                             # 실험 G (GVHMR) 참고값
    height["gvhmr_reference"] = dict(G0=hyb["means"]["G0"]["height_rmse"], Ga2=hyb["means"]["Ga2"]["height_rmse"],
                                     ga2_minus_g0=hyb["minus_G0"]["Ga2"]["height_rmse"])
    ci = height["ga2_minus_g0"]["height_rmse"]["ci"]
    height["verdict"] = "통한다" if ci[1] < 0 else ("나빠진다" if ci[0] > 0 else "차이를 확인하지 못함")

    rows = list(csv.DictReader(open(data / "gemx_out" / "aist" / "log.csv", encoding="utf-8")))
    frames = sum(int(r["frames"]) for r in rows)
    sec = sum(float(r["seconds"]) for r in rows)
    timing = dict(n=len(rows), frames=frames, seconds=sec, sec_per_frame=sec / frames,
                  peak_vram_gb_max=max(float(r["peak_vram_gb"]) for r in rows), gpu=rows[0]["gpu"],
                  filled_frames=sum(int(r["filled_frames"]) for r in rows))

    out = dict(compare=cmp_, height=height, timing=timing, height_per_seq=hs)
    json.dump(out, open(res / "capture" / "gemx.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    write_md(out, res / "capture" / "gemx.md")
    print((res / "capture" / "gemx.md").read_text(encoding="utf-8"))


def fd(p, nd=1):
    return f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}] ({p['n_lower']}/{p['n']} 낮음)"


def write_md(r, path):
    c, h, t = r["compare"], r["height"], r["timing"]
    L = ["# GEM-X: AIST++ 30시퀀스 (c01, 30fps)", "",
         "`scripts/s29_gemx_eval.py`가 만든 표. 지표 정의는 s17과 같다(몸 12관절, 카메라 기준, 엉덩이 중심, MediaPipe가 검출한 프레임만). "
         "짝 차이는 시퀀스 단위, 95% 구간은 부트스트랩 1만 번(시드 0). 골반 높이의 MediaPipe 열은 원본에 세계 높이가 없어서 후처리(full) 값이다.", "",
         f"## 추정기 비교 ({c['n']}시퀀스)", "",
         "| 지표 | MediaPipe | GVHMR | GEM-X | GEM-X − MediaPipe | GEM-X − GVHMR |", "|---|---|---|---|---|---|"]
    for k in KEYS:
        m = c["means"][k]
        nd = 2 if k == "height_rmse" else 1
        L.append(f"| {KO[k]} | {m['mediapipe']:.{nd}f} | {m['gvhmr']:.{nd}f} | {m['gemx']:.{nd}f} | {fd(c['gemx_minus_mp'][k], nd)} | {fd(c['gemx_minus_gvhmr'][k], nd)} |")
    L += ["", f"GEM-X 축 상관(MediaPipe 대비 x, y, z): {', '.join(f'{x:.2f}' for x in c['axis_corr'])}. "
          f"MediaPipe가 검출했는데 GEM-X 결과가 없는 프레임: {c['n_missing']}개. 두 json의 MediaPipe 원본 숫자 일치: {'예' if c['mp_same'] else '아니오'}.", "",
          f"## 높이 복원 (G0 → Ga2, {h['n']}시퀀스)", "",
          "| | G0 (GEM-X 단독) | Ga2 (+ 높이 복원, GEM-X 투영 2D) | Ga2 − G0 |", "|---|---|---|---|"]
    for k in ("height_rmse", "mpjpe_cam_all", "pa_mpjpe_all", "accel"):
        nd = 2 if k == "height_rmse" else 1
        L.append(f"| {KO[k]} | {h['means']['G0'][k]:.{nd}f} | {h['means']['Ga2'][k]:.{nd}f} | {fd(h['ga2_minus_g0'][k], nd)} |")
    g = h["gvhmr_reference"]
    L += ["", f"판단(골반 높이 RMSE의 Ga2 − G0 구간이 0 아래면 통한다): {h['verdict']}.",
          f"참고 (실험 G, GVHMR): G0 {g['G0']:.2f} → Ga2 {g['Ga2']:.2f} cm, 차이 {fd(g['ga2_minus_g0'], 2)}.",
          f"확인: 세계→카메라 회전으로 옮긴 G0과 GEM-X 카메라 좌표의 차이 최대 {h['rot_resid_mm_max']:.3f}mm.", "",
          "## 처리 시간", "",
          f"{t['gpu']}, {t['n']}영상 {t['frames']}프레임(30fps), 합계 {t['seconds']:.0f}초, 프레임당 {t['sec_per_frame']:.3f}초, "
          f"피크 VRAM 최대 {t['peak_vram_gb_max']:.1f}GB(torch 할당 기준). 사람 상자를 보간으로 채운 프레임 {t['filled_frames']}개.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
