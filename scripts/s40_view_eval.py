"""
[40단계] 카메라 각도별 정확도와 여러 시점 합치기 (docs/mocap/mocap_views.md)

1. 카메라마다 (c01~c09) 정답을 그 카메라 좌표로 옮겨 s17과 같은 지표로 평가한다.
   MediaPipe(원본, 높이는 후처리), GVHMR, GEM-X(s18·s28로 33관절), 높이는 G0, Ga2(none), Ga2 + 규칙 (c) (s32의 eval_estimator).
2. 프레임마다 사람 정면 기준 카메라 각도를 정답과 카메라 위치로 구해, 각도 구간별 MPJPE를 낸다.
3. 여러 시점 합치기: GEM-X 카메라 좌표 관절을 알려진 외부 파라미터로 세계 좌표에 옮겨 (a) 단순 평균 (b) MediaPipe visibility 가중 평균.
   같은 조합의 MediaPipe 2D DLT 삼각측량. 조합은 c01을 포함하는 모든 조합 (k = 1, 2, 3, 5, 9).
s16, s17, s18, s20, s22, s26, s28, s32는 고치지 않고 불러 쓴다.

입력: data/aist_gt/subset.txt, data/gt_aist/{keypoints3d, cameras}, data/aist_keypoints_views/c0X/fps30,
      data/gvhmr_out/aist (c01), data/gvhmr_out/aist_views/c0X, data/gemx_out/aist (c01), data/gemx_out/aist_views/c0X
출력: results/capture/views.json, views.md, results/figures/capture_views.png
사용: python s40_view_eval.py
"""
import itertools
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

import s16_gt_fetch_aist as s16
import s17_gt_eval as ev
import s18_hmr_to_mediapipe as s18
import s20_two_view as s20
import s22_hybrid as hy
import s28_gemx_to_mediapipe as s28
import s32_flight_confirm as fc
import motion_post as pp
from common import DATA_DIR, RESULTS_DIR

CAMS = [f"c0{i}" for i in range(1, 10)]
FLIP = np.array([1.0, -1.0, 1.0])
BINS = [("front", 0, 30), ("diagonal", 30, 60), ("side", 60, 120), ("back", 120, 180.01)]
KS = [1, 2, 3, 5, 9]
EST = ["mediapipe", "gvhmr", "gemx"]
HIPS = [pp.L_HIP, pp.R_HIP]


# ------------------------------------------------------------------ 경로
def kp_dir(cam):
    return DATA_DIR / "aist_keypoints_views" / cam / "fps30"


def hmr_npz(est, cam, seq):
    name = seq.replace("_cAll_", f"_{cam}_") + ".npz"
    if cam == "c01":
        return DATA_DIR / f"{est}_out" / "aist" / name
    return DATA_DIR / f"{est}_out" / "aist_views" / cam / name


def save_gt_cam(raw_dir, gt_dir, seq, cam):
    """s16.save_gt와 같은 내용을 카메라 cam으로 (임시 폴더용)"""
    out = gt_dir / f"{seq}.npz"
    if out.exists():
        return
    with open(raw_dir / "keypoints3d" / f"{seq}.pkl", "rb") as f:
        d = s16.NumpyOnly(f).load()
    c = s20.camera(raw_dir, seq, cam)
    cams = json.loads((raw_dir / "cameras" / f"{c['setting']}.json").read_text())
    size = next(x for x in cams if x["name"] == cam)["size"]
    np.savez_compressed(out, kp3d=d["keypoints3d_optim"].astype(np.float32), kp3d_frame=d["keypoints3d"].astype(np.float32),
                        K=c["K"], dist=c["dist"], R=c["R"], t=c["t"], size=np.asarray(size), fps=60.0, setting=c["setting"], camera=cam)


# ------------------------------------------------------------------ 1. 카메라별 평가
def prepare(seq, kp, gt, hmr_dir=None):
    """s20.prepare와 같은 계산을 폴더를 받아서 (s20.prepare는 c01 폴더가 고정)"""
    d = ev.load_sequence(seq, kp, gt, hmr_dir)
    fps, frames = d["fps"], d["frames"]
    t = np.arange(frames.min(), frames.max() + 1)
    gi = np.round(d["src_frames"][t] * 60.0 / d["src_fps"]).astype(int)
    keep = gi < len(d["gt"])
    t, gi = t[keep], gi[keep]
    det = np.isin(t, frames)
    g_cam = ev.centered((d["gt"][gi] @ d["R"].T + d["t"]) * FLIP / 100.0)
    acc_g = np.zeros_like(g_cam)
    acc_g[1:-1] = (g_cam[2:] - 2 * g_cam[1:-1] + g_cam[:-2]) * fps ** 2
    _, raw, _, _ = pp.fill_gaps(frames, d["world"], d["image"])
    ctx = dict(seq=seq, d=d, fps=fps, t=t, gi=gi, keep=keep, det=det, g_cam=g_cam, acc_g=acc_g, raw=raw[keep])
    if d["hmr"] is not None:
        h = d["hmr"]
        pos = np.clip(np.searchsorted(h["src_frames"], d["src_frames"][t]), 0, len(h["src_frames"]) - 1)
        ctx["hmr"], ctx["hmr_has"], ctx["hmr_wg"] = h["world"][pos], h["src_frames"][pos] == d["src_frames"][t], h["world_global"][pos]
    return ctx


def azimuth(ctx):
    """프레임별 |사람 정면 − 카메라 방향| 수평 각도 [도] (0 = 정면에서 찍음)"""
    d = ctx["d"]
    g = d["gt"][ctx["gi"]] / 100.0
    fwd = np.cross(g[:, ev.L_HIP] - g[:, ev.R_HIP], [0.0, 1.0, 0.0])
    fwd[:, 1] = 0
    pel = (g[:, ev.L_HIP] + g[:, ev.R_HIP]) / 2
    C = -d["R"].T @ d["t"] / 100.0
    v = C[None] - pel
    v[:, 1] = 0
    cosang = (fwd * v).sum(1) / (np.linalg.norm(fwd, axis=1) * np.linalg.norm(v, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cosang, -1, 1)))


def gt_height(ctx):
    sig = ev.gt_signals(ctx["d"])
    gt_h, air = sig["pelvis_h"][ctx["gi"]], sig["air"][ctx["gi"]]
    jumps = [(s, e) for s, e in ev.runs_min(air, max(3, int(round(0.1 * ctx["fps"])))) if s > 0 and e < len(ctx["t"]) - 1]
    return gt_h, jumps


def height_mp(ctx):
    """MediaPipe 후처리(full)의 골반 높이 RMSE (s17과 같은 정의)"""
    d = ctx["d"]
    gt_h, jumps = gt_height(ctx)
    seq33, _, _ = ev.run_post(d["frames"], d["world"], d["image"], ctx["fps"])
    return ev.height_metrics(seq33[ctx["keep"]][:, HIPS, 1].mean(1), gt_h, ctx["det"], jumps)["height_rmse"]


def height_g0(ctx):
    """추정기 세계 좌표(G0)의 골반 높이 RMSE (s17 --hmr과 같은 정의)"""
    gt_h, jumps = gt_height(ctx)
    m = ctx["det"] & ctx["hmr_has"]
    return ev.height_metrics(ctx["hmr_wg"][:, HIPS, 1].mean(1), gt_h, m, jumps)["height_rmse"]


def seq_vals(v, fr, m):
    out = dict(accel=v["accel"])
    for k, x in fr.items():
        y = x[m]
        y = y[np.isfinite(y)]
        out[k] = float(y.mean()) if len(y) else None
    return out


def convert_dirs(tmp, seqs):
    """카메라마다 정답(그 카메라), s18 형식 GVHMR·GEM-X, s22용 이름 바꾼 npz를 임시 폴더에"""
    raw = DATA_DIR / "gt_aist"
    missing = {}
    for cam in CAMS:
        for sub in ("gt", "gvhmr_mp", "gemx_mp", "gvhmr_s22", "gemx_s22"):
            (tmp / sub / cam).mkdir(parents=True, exist_ok=True)
        for seq in seqs:
            save_gt_cam(raw, tmp / "gt" / cam, seq, cam)
            c01name = seq.replace("_cAll_", "_c01_") + ".npz"
            for est in ("gvhmr", "gemx"):
                p = hmr_npz(est, cam, seq)
                if not p.exists():
                    missing.setdefault(cam, []).append(f"{est}:{seq}")
                    continue
                if est == "gvhmr":
                    save, _ = s18.convert(p)
                    shutil.copy2(p, tmp / "gvhmr_s22" / cam / c01name)
                else:
                    save, _ = s28.convert(p, Path("없음"))
                    z = dict(np.load(p))
                    names = z["joint_names"]
                    z["joints_incam"] = s28.soma_names_to_mp33(z["joints_incam"], names, y_down=True)
                    z["joints_global"] = s28.soma_names_to_mp33(z["joints_global"], names, y_down=False)
                    z["joint_names"] = np.asarray([f"mp{i}" for i in range(33)])
                    np.savez(tmp / "gemx_s22" / cam / c01name, **z)
                np.savez(tmp / f"{est}_mp" / cam / f"{seq}.npz", **save)
    return missing


def eval_cameras(tmp, seqs, thr):
    per = {cam: {} for cam in CAMS}
    frames = {cam: {} for cam in CAMS}
    for cam in CAMS:
        gt = tmp / "gt" / cam
        for seq in seqs:
            if not (kp_dir(cam) / f"{seq}.npz").exists():
                continue
            r, fr_all = {}, {}
            for est in ("gvhmr", "gemx"):
                hdir = tmp / f"{est}_mp" / cam
                if not (hdir / f"{seq}.npz").exists():
                    continue
                ctx = prepare(seq, kp_dir(cam), gt, hdir)
                if len(ctx["d"]["frames"]) < 30:
                    break
                if "mediapipe" not in r:
                    v, fr = s20.measure(ctx, ctx["raw"], ctx["det"])
                    r["mediapipe"], fr_all["mediapipe"] = seq_vals(v, fr, ctx["det"]), fr["mpjpe_cam"]
                    r["mediapipe"]["height_rmse"] = height_mp(ctx)
                    az = azimuth(ctx)
                    frames[cam][seq] = dict(az=az, det=ctx["det"])
                m = ctx["det"] & ctx["hmr_has"]
                v, fr = s20.measure(ctx, ctx["hmr"], m)
                r[est], fr_all[est] = seq_vals(v, fr, m), fr["mpjpe_cam"]
                r[est]["height_g0"] = height_g0(ctx)
            if r:
                r["az_median"] = float(np.median(frames[cam][seq]["az"][frames[cam][seq]["det"]]))
                per[cam][seq] = r
                frames[cam][seq]["mpjpe"] = fr_all
        print(f"[평가] {cam}: {len(per[cam])}개", flush=True)
    # 높이 복원 (s22 Ga2, 규칙 none/c) — 추정기·카메라마다
    orig = hy.smplx_to_mp33
    for est in ("gvhmr", "gemx"):
        hy.smplx_to_mp33 = orig if est == "gvhmr" else (lambda J, names: J)
        for cam in CAMS:
            ss = [s for s in per[cam] if est in per[cam][s]]
            hp, _ = fc.eval_estimator(ss, kp_dir(cam), tmp / "gt" / cam, tmp / f"{est}_s22" / cam, thr)
            for s in ss:
                per[cam][s][est]["height_ga2"] = hp[s]["none"]["height_rmse"]
                per[cam][s][est]["height_ga2_c"] = hp[s]["c"]["height_rmse"]
                per[cam][s][est]["s22_mpjpe_check"] = hp[s]["G0"]["mpjpe"]
            print(f"[높이] {est} {cam}", flush=True)
    hy.smplx_to_mp33 = orig
    return per, frames


def summarize_cameras(per, frames, seqs):
    keys = ["mpjpe_cam", "pa_mpjpe", "ang_knee", "ang_elbow", "accel"]
    cam_tab = {}
    for cam in CAMS:
        ss = list(per[cam])
        row = dict(n=len(ss), az_mean=float(np.mean([per[cam][s]["az_median"] for s in ss])))
        for est in EST:
            vals = {k: float(np.mean([per[cam][s][est][k] for s in ss if est in per[cam][s] and per[cam][s][est][k] is not None]))
                    for k in keys}
            hk = ["height_rmse"] if est == "mediapipe" else ["height_g0", "height_ga2", "height_ga2_c"]
            for k in hk:
                vals[k] = float(np.mean([per[cam][s][est][k] for s in ss if est in per[cam][s]]))
            row[est] = vals
        cam_tab[cam] = row
    # H2: 카메라마다 GEM-X − GVHMR
    h2 = {}
    for cam in CAMS:
        a = {s: per[cam][s]["gvhmr"]["mpjpe_cam"] for s in per[cam] if "gvhmr" in per[cam][s]}
        b = {s: per[cam][s]["gemx"]["mpjpe_cam"] for s in per[cam] if "gemx" in per[cam][s]}
        h2[cam] = ev.paired(a, b)
    # 각도 구간: 시퀀스마다 모든 카메라 프레임을 모아 구간 평균
    bins = {est: {b: {} for b, _, _ in BINS} for est in EST}
    nfr = {est: {b: 0 for b, _, _ in BINS} for est in EST}
    for est in EST:
        for seq in seqs:
            acc = {b: [] for b, _, _ in BINS}
            for cam in CAMS:
                f = frames[cam].get(seq)
                if f is None or est not in f.get("mpjpe", {}):
                    continue
                x = f["mpjpe"][est]
                for b, lo, hi in BINS:
                    m = (f["az"] >= lo) & (f["az"] < hi) & np.isfinite(x)
                    acc[b].append(x[m])
            for b, _, _ in BINS:
                y = np.concatenate(acc[b]) if acc[b] else np.array([])
                nfr[est][b] += len(y)
                if len(y) >= ev.MIN_SEG_FRAMES:
                    bins[est][b][seq] = float(y.mean())
    bin_tab = {est: {b: dict(mean=float(np.mean(list(bins[est][b].values()))) if bins[est][b] else None, n_seq=len(bins[est][b]),
                             n_frames=nfr[est][b]) for b, _, _ in BINS} for est in EST}
    h1 = {est: dict(side_minus_front=ev.paired(bins[est]["front"], bins[est]["side"]),
                    back_minus_front=ev.paired(bins[est]["front"], bins[est]["back"]),
                    diagonal_minus_front=ev.paired(bins[est]["front"], bins[est]["diagonal"])) for est in EST}
    return cam_tab, h2, bin_tab, h1


# ------------------------------------------------------------------ 3. 여러 시점 합치기
def view_data(seq, ctx1):
    """c01 시간축(ctx1의 t)에 맞춘 카메라별 GEM-X 33관절(c01 카메라 방향, 골반 중심), MediaPipe 2D, 카메라"""
    raw = DATA_DIR / "gt_aist"
    src = ctx1["d"]["src_frames"][ctx1["t"]]
    out = {}
    for cam in CAMS:
        c = s20.camera(raw, seq, cam)
        item = dict(cam=c)
        p = hmr_npz("gemx", cam, seq)
        if p.exists():
            z = np.load(p)
            J = s28.soma_names_to_mp33(z["joints_incam"], z["joint_names"], y_down=True).astype(np.float64)   # 카메라 좌표 m (y 아래)
            pos = np.clip(np.searchsorted(z["src_frames"], src), 0, len(z["src_frames"]) - 1)
            has = z["src_frames"][pos] == src
            Xw = (J[pos] * 100.0 - c["t"]) @ c["R"]                                                         # AIST 세계 좌표 cm
            Xw = np.where(has[:, None, None], Xw, np.nan)
            Xw -= Xw[:, HIPS].mean(1, keepdims=True)
            item["gemx_w"] = Xw
        k = kp_dir(cam) / f"{seq}.npz"
        if k.exists():
            zk = np.load(k, allow_pickle=True)
            pos = np.clip(np.searchsorted(zk["src_frames"], src), 0, len(zk["src_frames"]) - 1)
            has = zk["src_frames"][pos] == src
            img = zk["image"][pos].astype(np.float64)
            img[~has] = np.nan
            item["img"] = img
        out[cam] = item
    return out


def to_c01(Xw_centered, c1):
    return (Xw_centered @ c1["R"].T) * FLIP / 100.0


def fuse_gemx(views, combo, weighted):
    X = np.stack([views[c]["gemx_w"] for c in combo])                                    # (V,T,33,3)
    if weighted:
        w = np.stack([np.nan_to_num(views[c]["img"][..., 3], nan=0.0) for c in combo])   # (V,T,33)
    else:
        w = np.ones(X.shape[:3])
    w = np.where(np.isfinite(X[..., 0]), w, 0.0)
    zero = w.sum(0, keepdims=True) <= 0
    w = np.where(zero & np.isfinite(X[..., 0]), 1.0, w)
    num = np.nansum(np.nan_to_num(X) * w[..., None], 0)
    den = w.sum(0)[..., None]
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def triangulate_n(views, combo):
    """s20.triangulate를 N대로: visibility 가중 DLT, 두 대 이상에서 값이 있는 점만. 반환 세계 좌표 cm (T,33,3)"""
    imgs = [views[c]["img"] for c in combo]
    T = imgs[0].shape[0]
    out = np.full((T, 33, 3), np.nan)
    fin = np.stack([np.isfinite(im[..., 0]) for im in imgs])                              # (V,T,33)
    ok = fin.sum(0) >= 2
    if not ok.any():
        return out
    rows = []
    for im, c, f in zip(imgs, combo, fin):
        cam = views[c]["cam"]
        px = np.where(f[..., None], im[..., :2], 0.0)[ok]
        xy = s20.undistort(px, cam)
        w = (np.clip(np.nan_to_num(im[..., 3], nan=0.0), 0.05, 1.0) * f)[ok][:, None]
        P = np.hstack([cam["R"], cam["t"][:, None]])
        rows += [w * (xy[:, :1] * P[2] - P[0]), w * (xy[:, 1:] * P[2] - P[1])]
    A = np.stack(rows, 1)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1]
    out[ok] = X[:, :3] / X[:, 3:]
    return out


def combos():
    others = CAMS[1:]
    return {k: [("c01",) + c for c in itertools.combinations(others, k - 1)] for k in KS}


def eval_fusion(seqs):
    allc = [c for k in KS for c in combos()[k]]
    res = {"gemx_mean": {}, "gemx_weighted": {}, "dlt": {}}
    for seq in seqs:
        ctx1 = prepare(seq, kp_dir("c01"), DATA_DIR / "aist_gt")
        views = view_data(seq, ctx1)
        c1 = views["c01"]["cam"]
        det = ctx1["det"]
        for combo in allc:
            key = "+".join(combo)
            if all("gemx_w" in views[c] for c in combo):
                for name, wtd in (("gemx_mean", False), ("gemx_weighted", True)):
                    X = to_c01(fuse_gemx(views, combo, wtd), c1)
                    m = det & np.isfinite(X[:, ev.COCO2MP][:, ev.BODY]).all((1, 2))
                    v, fr = s20.measure(ctx1, np.nan_to_num(X), m)
                    res[name].setdefault(key, {})[seq] = dict(mpjpe=float(np.nanmean(fr["mpjpe_cam"][m])), pa=float(np.nanmean(fr["pa_mpjpe"][m])))
            if len(combo) >= 2 and all("img" in views[c] for c in combo):
                Xw = triangulate_n(views, combo)
                Xc = (Xw @ c1["R"].T + c1["t"]) * FLIP / 100.0
                both = det & np.isfinite(Xc[:, ev.COCO2MP][:, ev.BODY]).all((1, 2))
                filled = np.where(both[:, None, None], Xc, ctx1["raw"])
                v, fr = s20.measure(ctx1, filled, det)
                res["dlt"].setdefault(key, {})[seq] = dict(mpjpe=float(np.nanmean(fr["mpjpe_cam"][det])), pa=float(np.nanmean(fr["pa_mpjpe"][det])),
                                                           filled=int((det & ~both).sum()))
        print(f"[합치기] {seq}", flush=True)
    return res


def summarize_fusion(res):
    cmb = combos()
    col = lambda name, key, k="mpjpe": {s: v[k] for s, v in res[name].get(key, {}).items()}   # noqa: E731
    mean = lambda d: float(np.mean(list(d.values()))) if d else None                         # noqa: E731
    out = {"by_k": {}}
    for name in res:
        out["by_k"][name] = {}
        for k in KS:
            keys = ["+".join(c) for c in cmb[k] if "+".join(c) in res[name]]
            if not keys:
                continue
            ms = {key: mean(col(name, key)) for key in keys}
            pas = {key: mean(col(name, key, "pa")) for key in keys}
            best, worst = min(ms, key=ms.get), max(ms, key=ms.get)
            out["by_k"][name][k] = dict(n_combos=len(keys), mpjpe=float(np.mean(list(ms.values()))), pa=float(np.mean(list(pas.values()))),
                                        best=(best, ms[best]), worst=(worst, ms[worst]))
    c12, c1, all9 = "c01+c02", "c01", "+".join(CAMS)
    out["c01_c02"] = {name: mean(col(name, c12)) for name in res}
    out["H3_decreasing"] = all(out["by_k"]["gemx_mean"][a]["mpjpe"] > out["by_k"]["gemx_mean"][b]["mpjpe"] for a, b in zip(KS, KS[1:]))
    out["H3_c01c02_minus_c01"] = ev.paired(col("gemx_mean", c1), col("gemx_mean", c12))
    out["H4_weighted_minus_mean_9"] = ev.paired(col("gemx_mean", all9), col("gemx_weighted", all9))
    out["H4_weighted_minus_mean_c01c02"] = ev.paired(col("gemx_mean", c12), col("gemx_weighted", c12))
    out["H5_gemx_minus_dlt_c01c02"] = ev.paired(col("dlt", c12), col("gemx_mean", c12))
    out["H5_dlt_minus_gemx_9"] = ev.paired(col("gemx_mean", all9), col("dlt", all9))
    return out


# ------------------------------------------------------------------ 출력
def f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def fd(p, nd=1):
    return f"{p['mean']:+.{nd}f} [{p['ci'][0]:+.{nd}f}, {p['ci'][1]:+.{nd}f}] (n={p['n']})"


def write_md(r, path):
    ct, L = r["cameras"], ["# 카메라 각도와 여러 시점 합치기 (AIST++ 30시퀀스 × 카메라 9대)", "",
                           "계획: `docs/mocap/mocap_views.md`. 짝 차이는 시퀀스 단위 부트스트랩 95% 구간.", ""]
    L += ["## 카메라별 (시퀀스 평균)", "",
          "| 카메라 | 각도 중앙값 [도] | MPJPE MP / GVHMR / GEM-X [mm] | PA-MPJPE MP / GVHMR / GEM-X | 무릎 각도 [도] | 팔꿈치 각도 [도] | 가속도 [m/s²] |",
          "|---|---|---|---|---|---|---|"]
    for cam in CAMS:
        c = ct[cam]
        g = lambda k, nd=1: " / ".join(f(c[e][k], nd) for e in EST)   # noqa: E731
        L.append(f"| {cam} | {c['az_mean']:.0f} | {g('mpjpe_cam')} | {g('pa_mpjpe')} | {g('ang_knee')} | {g('ang_elbow')} | {g('accel')} |")
    L += ["", "| 카메라 | 골반 높이 MP 후처리 [cm] | GVHMR G0 / Ga2 / Ga2+c | GEM-X G0 / Ga2 / Ga2+c | GEM-X − GVHMR MPJPE |", "|---|---|---|---|---|"]
    for cam in CAMS:
        c = ct[cam]
        h = lambda e: " / ".join(f(c[e][k], 2) for k in ("height_g0", "height_ga2", "height_ga2_c"))   # noqa: E731
        L.append(f"| {cam} | {f(c['mediapipe']['height_rmse'], 2)} | {h('gvhmr')} | {h('gemx')} | {fd(r['H2'][cam])} |")
    L += ["", f"- H2 (GEM-X가 9대 모두에서 GVHMR보다 나음): {r['verdict']['H2']}", "",
          "## 각도 구간별 MPJPE (시퀀스마다 모든 카메라 프레임을 모은 평균) [mm]", "",
          "| 방법 | " + " | ".join(f"{b} {lo:.0f}~{min(hi, 180):.0f}°" for b, lo, hi in BINS) + " | 측면 − 정면 | 뒤 − 정면 |",
          "|---|" + "---|" * (len(BINS) + 2)]
    for est in EST:
        bt, h = r["angle_bins"][est], r["H1"][est]
        L.append(f"| {est} | " + " | ".join(f"{f(bt[b]['mean'])} ({bt[b]['n_frames']}f)" for b, _, _ in BINS) +
                 f" | {fd(h['side_minus_front'])} | {fd(h['back_minus_front'])} |")
    L += ["", f"- H1 (측면 − 정면 하한 > 0): " + ", ".join(f"{e} {r['verdict']['H1'][e]}" for e in EST), "",
          "## 여러 시점 합치기 (c01 카메라 좌표, c01 MediaPipe 검출 프레임) [mm]", "",
          "| k | 조합 수 | GEM-X 단순 평균 | GEM-X 가중 평균 | MediaPipe DLT | GEM-X 단순 가장 좋은 / 나쁜 조합 |", "|---|---|---|---|---|---|"]
    fu = r["fusion"]
    for k in KS:
        row = lambda n: fu["by_k"][n].get(k) or fu["by_k"][n].get(str(k))   # noqa: E731
        a, b, c = row("gemx_mean"), row("gemx_weighted"), row("dlt")
        L.append(f"| {k} | {a['n_combos']} | {a['mpjpe']:.1f} (PA {a['pa']:.1f}) | {b['mpjpe']:.1f} | {f(c['mpjpe']) if c else '-'} | "
                 f"{a['best'][0]} {a['best'][1]:.1f} / {a['worst'][0]} {a['worst'][1]:.1f} |")
    L += ["", f"- c01+c02: GEM-X 단순 {f(fu['c01_c02']['gemx_mean'])}, 가중 {f(fu['c01_c02']['gemx_weighted'])}, MediaPipe DLT {f(fu['c01_c02']['dlt'])} "
          "(실험 D 68.0). GEM-X c01 단일 기준 62.6.",
          f"- H3 (k가 커질수록 줄고, c01+c02 − c01 상한 < 0): 줄어듦 {fu['H3_decreasing']}, {fd(fu['H3_c01c02_minus_c01'])} → {r['verdict']['H3']}",
          f"- H4 (가중 − 단순 상한 < 0): 9대 {fd(fu['H4_weighted_minus_mean_9'])}, c01+c02 {fd(fu['H4_weighted_minus_mean_c01c02'])} → {r['verdict']['H4']}",
          f"- H5: c01+c02 GEM-X − DLT {fd(fu['H5_gemx_minus_dlt_c01c02'])}, 9대 DLT − GEM-X {fd(fu['H5_dlt_minus_gemx_9'])} → {r['verdict']['H5']}",
          "", f"- 확인: {r['checks']}", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")


def figure(r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"mediapipe": "#666666", "gvhmr": "#257de0", "gemx": "#f47230"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for est in EST:
        xs = [r["cameras"][c]["az_mean"] for c in CAMS]
        ys = [r["cameras"][c][est]["mpjpe_cam"] for c in CAMS]
        ax[0].scatter(xs, ys, color=cols[est], label=est, s=28)
        for c, x, y in zip(CAMS, xs, ys):
            ax[0].annotate(c, (x, y), fontsize=6, color=cols[est], xytext=(3, 2), textcoords="offset points")
    ax[0].set_xlabel("camera angle from the dancer's front (deg, median)")
    ax[0].set_title("MPJPE per camera (mm)", loc="left", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False)
    x = np.arange(len(BINS))
    for i, est in enumerate(EST):
        vals = [r["angle_bins"][est][b]["mean"] or 0 for b, _, _ in BINS]
        ax[1].bar(x + (i - 1) * 0.27, vals, 0.27, color=cols[est], label=est)
    ax[1].set_xticks(x, [f"{b}\n{lo:.0f}-{min(hi, 180):.0f}" for b, lo, hi in BINS], fontsize=8)
    ax[1].set_title("MPJPE by frame angle (mm)", loc="left", fontsize=10)
    fu = r["fusion"]["by_k"]
    for name, color, lab in (("gemx_mean", "#f47230", "GEM-X mean"), ("gemx_weighted", "#c0392b", "GEM-X weighted"), ("dlt", "#666666", "MediaPipe DLT")):
        ks = [k for k in KS if (fu[name].get(k) or fu[name].get(str(k)))]
        ax[2].plot(ks, [(fu[name].get(k) or fu[name].get(str(k)))["mpjpe"] for k in ks], "o-", color=color, label=lab)
    ax[2].axhline(62.6, color="#f47230", lw=0.8, ls=":")
    ax[2].axhline(68.0, color="#666666", lw=0.8, ls=":")
    ax[2].set_xticks(KS)
    ax[2].set_xlabel("number of cameras (mean over all combos with c01)")
    ax[2].set_title("Multi-view fusion MPJPE (mm, c01 frame)", loc="left", fontsize=10)
    ax[2].legend(fontsize=8, frameon=False)
    fig.suptitle("AIST++ 30 sequences x 9 cameras. Dotted: GEM-X c01 alone (62.6), MediaPipe 2-view DLT in exp. D (68.0)",
                 x=0.01, ha="left", fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    seqs = (DATA_DIR / "aist_gt" / "subset.txt").read_text().split()
    thr_c = json.load(open(RESULTS_DIR / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]
    thr = dict(fast=thr_c["fast_ankle_speed_mps"], rot=thr_c["rot_yaw_rate_dps"])
    tmp = Path(tempfile.mkdtemp(prefix="views_eval_"))
    try:
        missing = convert_dirs(tmp, seqs)
        print(f"없는 추정기 결과: { {k: len(v) for k, v in missing.items()} }", flush=True)
        per, frames = eval_cameras(tmp, seqs, thr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    cam_tab, h2, bin_tab, h1 = summarize_cameras(per, frames, seqs)
    fres = eval_fusion(seqs)
    fu = summarize_fusion(fres)
    verdict = dict(
        H1={e: ("맞음" if h1[e]["side_minus_front"]["ci"][0] > 0 else "아님") for e in EST},
        H2=("맞음" if all(h2[c]["ci"][1] < 0 for c in CAMS) else f"아님 ({sum(h2[c]['ci'][1] < 0 for c in CAMS)}/9대에서 맞음)"),
        H3=("맞음" if fu["H3_decreasing"] and fu["H3_c01c02_minus_c01"]["ci"][1] < 0 else "아님"),
        H4=("맞음" if fu["H4_weighted_minus_mean_9"]["ci"][1] < 0 and fu["H4_weighted_minus_mean_c01c02"]["ci"][1] < 0 else "아님"),
        H5=f"c01+c02 GEM-X가 나음 {fu['H5_gemx_minus_dlt_c01c02']['ci'][1] < 0}, 9대 DLT가 나음 {fu['H5_dlt_minus_gemx_9']['ci'][1] < 0}")
    c01 = cam_tab["c01"]
    s22chk = max(abs(per[c][s][e]["s22_mpjpe_check"] - per[c][s][e]["mpjpe_cam"]) for c in CAMS for s in per[c] for e in ("gvhmr", "gemx") if e in per[c][s])
    checks = (f"c01 MPJPE MP {c01['mediapipe']['mpjpe_cam']:.1f} / GVHMR {c01['gvhmr']['mpjpe_cam']:.1f} / GEM-X {c01['gemx']['mpjpe_cam']:.1f} "
              f"(실험 C·GEM-X 126.0 / 85.1 / 62.6), k=1 GEM-X 합치기 {fu['by_k']['gemx_mean'][1]['mpjpe']:.1f}, "
              f"s22 G0 MPJPE와 s17 방식 차이 최대 {s22chk:.3f}mm, 없는 추정기 결과 { {k: len(v) for k, v in missing.items()} }")
    r = dict(cameras=cam_tab, H2=h2, angle_bins=bin_tab, H1=h1, fusion=fu, verdict=verdict, checks=checks, missing=missing,
             per_seq=per, fusion_per_combo=fres, seconds=time.time() - t0)
    json.dump(r, open(RESULTS_DIR / "capture" / "views.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    write_md(r, RESULTS_DIR / "capture" / "views.md")
    figure(r, RESULTS_DIR / "figures" / "capture_views.png")
    print((RESULTS_DIR / "capture" / "views.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
