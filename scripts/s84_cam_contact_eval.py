"""
[84단계] 움직이는 카메라 디딤 판정 M0~M3 조정·판정 (계획: docs/mocap/mocap_cam_contact.md, 결과를 보기 전에 커밋)

하위 명령
  prep-mp   s60(--mp dir)과 후처리에 넣을 MediaPipe npz를 영상 이름으로 만든다.
            --crops <s80 창 폴더> 이면 원본 MediaPipe를 창 좌표로 옮긴다 (u' = (u − x0)·1280/w, s81.mp_input과 같음).
            검출 안 된 프레임(관절이 모두 0)은 0으로 둔다 (s60이 미검출로 본다).
  eval      조정 세트(AIST++ 처음 30 팬·줌)에서 M1·M3 문턱을 고르고, 판정 세트(AIST++ 새 30 고정·팬·줌)에서 M0와 짝 비교한다.
            평가는 s81_camera_eval.evaluate 그대로 (solve에 bg와 변형만 넘긴다).
  ref       참고: MADS 12, 발차기 31 (판정에 안 씀)
폴더 (--work, 기본 C:/3DMoCap/cam_work)
  virtual_tune/<pan|zoom>/<c01 이름>_crop.npz, virtual_judge/...   s80 창
  gemx/<tune|judge>_<pan|zoom>/<c01 이름>.npz                      GEM-X static (팬·줌)
  bg/<tune|judge>_<static|pan|zoom>/<c01 이름>.npz                 s83 배경 움직임
출력: results/capture/mocap_cam_contact.json, results/figures/mocap_cam_contact.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import s17_gt_eval as ev
import s70_foot_contact as fc
from common import DATA_DIR, RESULTS_DIR

OUT_W = 1280
GRID = [0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30]
VARIANTS = ["m0", "m1", "m2", "m3"]
SETS = dict(tune=dict(kp=DATA_DIR / "aist_keypoints" / "fps30", gt=DATA_DIR / "aist_gt", static=DATA_DIR / "gemx_out" / "aist"),
            judge=dict(kp=DATA_DIR / "aist_keypoints_new" / "fps30", gt=DATA_DIR / "aist_gt_new", static=DATA_DIR / "gemx_out" / "aist_new"))
KEYS = ["recall", "precision", "f1", "foot_slide", "traj_rmse", "height_rmse", "mpjpe", "static_ratio"]


def prep_mp(kp_dir, out, crops=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for kp in sorted(Path(kp_dir).glob("*_cAll_*.npz")):
        name = kp.stem.replace("_cAll_", "_c01_")
        z = dict(np.load(kp, allow_pickle=True))
        if crops is not None:
            cp = Path(crops) / f"{name}_crop.npz"
            if not cp.exists():
                continue
            c = np.load(cp)
            f = np.clip(np.asarray(z["src_frames"], int), 0, len(c["x0"]) - 1)
            im = np.asarray(z["image"], np.float64).copy()
            zero = (im[..., :2] == 0).all(-1).all(-1)                       # 미검출 프레임
            scale = (OUT_W / c["w"][f])[:, None, None]
            im[..., :2] = (im[..., :2] - np.stack([c["x0"][f], c["y0"][f]], 1)[:, None]) * scale
            im[zero, :, :2] = 0
            z["image"] = im.astype(np.asarray(z["image"]).dtype)
        np.savez_compressed(out / f"{name}.npz", **z)
        n += 1
    print(f"[prep-mp] {n}개 → {out}")


def seq_list(kp, gt):
    """s81과 같은 빼는 규칙"""
    seqs, excluded = [], {}
    for s in (Path(gt) / "subset.txt").read_text().split():
        if not (Path(kp) / f"{s}.npz").exists():
            excluded[s] = "MediaPipe 키포인트 없음"
        elif len(ev.load_sequence(s, Path(kp), Path(gt))["frames"]) < 30:
            excluded[s] = "MediaPipe 검출 30프레임 미만"
        else:
            seqs.append(s)
    return seqs, excluded


def paths(work, set_name, kind, seq):
    name = seq.replace("_cAll_", "_c01_")
    w = Path(work)
    gx = SETS[set_name]["static"] / f"{name}.npz" if kind == "static" else w / "gemx" / f"{set_name}_{kind}" / f"{name}.npz"
    crop = None if kind == "static" else w / f"virtual_{set_name}" / kind / f"{name}_crop.npz"
    return gx, crop, w / "bg" / f"{set_name}_{kind}" / f"{name}.npz"


def one(job):
    """작업 하나: (세트, 종류, 시퀀스, [(변형, 문턱)...]) → {(변형, 문턱): 지표}"""
    set_name, kind, seq, variants, work, thr_fast = job
    import s81_camera_eval as s81
    s81.KP_DIR, s81.GT_DIR = SETS[set_name]["kp"], SETS[set_name]["gt"]
    gx, crop, bgp = paths(work, set_name, kind, seq)
    if not gx.exists() or not bgp.exists():
        return job[:3], None, f"{'GEM-X' if not gx.exists() else '배경'} 파일 없음"
    crop_d = dict(np.load(crop)) if crop is not None else None
    bg = dict(np.load(bgp, allow_pickle=True))
    out = {}
    for v, thr in variants:
        r = s81.evaluate(seq, gx, crop_d, thr_fast, solve_kw=dict(bg=bg, cam_contact=v, cam_thr=thr))
        r.pop("path_trace", None)
        c = fc.prf(r["contact"])
        r.update(recall=c["recall"] if r["contact"]["n_gt"] else None, precision=c["precision"] if r["contact"]["n_pred"] else None,
                 f1=c["f1"] if r["contact"]["n_gt"] else None)
        out[f"{v}@{thr}"] = r
    s = bg["bg_shift_pct"]
    meta = dict(bg_ok=float(bg["bg_ok"].mean()), bg_sift=float((bg["bg_method"] == 1).mean()), bg_farneback=float((bg["bg_method"] == 2).mean()),
                bg_shift_median=float(np.nanmedian(s)) if np.isfinite(s).any() else None,
                bg_shift_p90=float(np.nanpercentile(s, 90)) if np.isfinite(s).any() else None)
    if crop_d is not None:                                               # 실제 창 움직임 (원본 화소 → 창 가로 대비 %/초, s83과 같은 9점 정의 근사: 가운데 이동 + 줌)
        f = np.asarray(bg["src_frames"], int)
        cx = crop_d["x0"][f] + crop_d["w"][f] / 2
        meta["true_center_speed_pct_median"] = float(np.median(np.abs(np.diff(cx)) / crop_d["w"][f][1:] * 100 * bg["fps"]))
    return job[:3], dict(metrics=out, meta=meta), None


def run_jobs(jobs, n_proc):
    from concurrent.futures import ProcessPoolExecutor
    res, missing = {}, {}
    with ProcessPoolExecutor(n_proc) as ex:
        for key, r, err in ex.map(one, jobs):
            if err:
                missing["/".join(key)] = err
                continue
            res.setdefault(key[0], {}).setdefault(key[1], {})[key[2]] = r
            print(f"[{key[0]} {key[1]}] {key[2]}: " + " ".join(f"{k} 재현율 {m['recall'] if m['recall'] is None else round(m['recall'], 3)}"
                                                           for k, m in list(r["metrics"].items())[:4]), flush=True)
    return res, missing


def pooled(per, kinds, vkey):
    tot = dict(tp=0, n_pred=0, n_gt=0, n=0)
    for kind in kinds:
        for r in per.get(kind, {}).values():
            for k in tot:
                tot[k] += r["metrics"][vkey]["contact"][k]
    return fc.prf(tot)


def table(per_kind, vkey):
    col = lambda k: {s: r["metrics"][vkey].get(k) for s, r in per_kind.items()}  # noqa: E731
    return col


def summarize_kind(per_kind, chosen):
    """종류 하나(고정·팬·줌)의 변형별 평균, 모두 더한 접촉, M0와 짝 비교"""
    o = dict(n=len(per_kind), means={}, contact={}, minus_m0={})
    base = chosen["m0"]
    for v, vkey in chosen.items():
        col = table(per_kind, vkey)
        o["means"][v] = {k: (float(np.mean([x for x in col(k).values() if x is not None])) if any(x is not None for x in col(k).values()) else None) for k in KEYS}
        tot = {k: sum(r["metrics"][vkey]["contact"][k] for r in per_kind.values()) for k in ("tp", "n_pred", "n_gt", "n")}
        o["contact"][v] = fc.prf(tot)
        if v != "m0":
            b = table(per_kind, base)
            o["minus_m0"][v] = {k: ev.paired(b(k), col(k)) for k in KEYS}
    return o


def verdict(judge):
    out = {}
    for v in ("m1", "m2", "m3"):
        conds = {}
        for kind in ("pan", "zoom"):
            d = judge[kind]["minus_m0"][v]
            conds[f"{kind}_recall_lower"] = d["recall"]["ci"][0]
            conds[f"{kind}_slide_upper"] = d["foot_slide"]["ci"][1]
        d = judge["static"]["minus_m0"][v]
        conds.update(static_f1_lower=d["f1"]["ci"][0], static_slide_upper=d["foot_slide"]["ci"][1], static_height_upper=d["height_rmse"]["ci"][1])
        ok = (all(conds[f"{k}_recall_lower"] > 0 and conds[f"{k}_slide_upper"] < 0 for k in ("pan", "zoom"))
              and conds["static_f1_lower"] >= -0.01 and conds["static_slide_upper"] <= 0.5 and conds["static_height_upper"] <= 0.2)
        slide = float(np.mean([judge[k]["means"][v]["foot_slide"] for k in ("pan", "zoom")]))
        out[v] = dict(conditions=conds, passed=bool(ok), pan_zoom_slide_mean=slide)
    passed = [v for v in out if out[v]["passed"]]
    out["chosen"] = min(passed, key=lambda v: out[v]["pan_zoom_slide_mean"]) if passed else None
    return out


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    ax = axes[0]
    tg = res["tune"]["grid"]
    for v, c in (("m1", "#d62728"), ("m3", "#2ca02c")):
        ax.plot(GRID, [tg[v][str(t)]["f1"] for t in GRID], "o-", color=c, label=v.upper())
    for v, c in (("m0", "#888888"), ("m2", "#1f77b4")):
        ax.axhline(tg[v]["f1"], color=c, ls="--", label=v.upper())
    ax.set_xscale("log")
    ax.set_xlabel("background shift threshold [% width/s]")
    ax.set_title("tuning set (pan+zoom): contact F1", fontsize=10)
    ax.legend(fontsize=8)
    j = res["judge"]["summary"]
    kinds = ["static", "pan", "zoom"]
    x = np.arange(len(kinds))
    cols = {"m0": "#888888", "m1": "#d62728", "m2": "#1f77b4", "m3": "#2ca02c"}
    for ax, (k, label) in zip(axes[1:], (("recall", "contact recall"), ("foot_slide", "foot slide [cm/s]"), ("static_ratio", "frames judged static"))):
        for i, v in enumerate(VARIANTS):
            vals = [j[kd]["contact"][v]["recall"] if k == "recall" else j[kd]["means"][v][k] for kd in kinds]
            ax.bar(x + (i - 1.5) * 0.2, vals, 0.2, color=cols[v], label=v.upper())
        ax.set_xticks(x)
        ax.set_xticklabels(kinds)
        ax.set_title(f"judging set (AIST++ new 30): {label}", fontsize=10)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_all(work, n_proc, stage="all", prev=None):
    thr_fast = json.load(open(RESULTS_DIR / "capture" / "aist_fps30.json", encoding="utf-8"))["thresholds"]["fast_ankle_speed_mps"]
    out = dict(grid=GRID)
    if stage == "judge":
        out["tune"] = prev["tune"]
        chosen_thr = prev["tune"]["chosen_thr"]
        chosen = {"m0": "m0@None", "m1": f"m1@{chosen_thr['m1']}", "m2": "m2@None", "m3": f"m3@{chosen_thr['m3']}"}
        return judge_part(work, n_proc, thr_fast, chosen_thr, chosen, out)
    # 1) 조정 세트: M0, M2 한 번, M1·M3 문턱마다
    seqs, excl = seq_list(SETS["tune"]["kp"], SETS["tune"]["gt"])
    vlist = [("m0", None), ("m2", None)] + [(v, t) for v in ("m1", "m3") for t in GRID]
    per, miss = run_jobs([("tune", k, s, vlist, work, thr_fast) for k in ("pan", "zoom") for s in seqs], n_proc)
    tp = per.get("tune", {})
    grid = {v: pooled(tp, ("pan", "zoom"), f"{v}@None") for v in ("m0", "m2")}
    chosen_thr = {}
    for v in ("m1", "m3"):
        grid[v] = {str(t): pooled(tp, ("pan", "zoom"), f"{v}@{t}") for t in GRID}
        top = max(grid[v][str(t)]["f1"] for t in GRID)                    # F1 최대, 최대와 0.001 미만 차이면 그중 큰 문턱
        chosen_thr[v] = max(t for t in GRID if grid[v][str(t)]["f1"] > top - 1e-3)
    chosen = {"m0": "m0@None", "m1": f"m1@{chosen_thr['m1']}", "m2": "m2@None", "m3": f"m3@{chosen_thr['m3']}"}
    out["tune"] = dict(n_seqs=len(seqs), excluded=excl, missing=miss, grid=grid, chosen_thr=chosen_thr,
                       summary={k: summarize_kind(tp[k], chosen) for k in ("pan", "zoom") if k in tp},
                       per_seq={k: {s: dict(meta=r["meta"], **{v: r["metrics"][vk] for v, vk in chosen.items()}) for s, r in tp[k].items()} for k in tp})
    print("조정 문턱", chosen_thr, flush=True)
    if stage == "tune":
        return out
    return judge_part(work, n_proc, thr_fast, chosen_thr, chosen, out)


def judge_part(work, n_proc, thr_fast, chosen_thr, chosen, out):
    # 2) 판정 세트
    seqs, excl = seq_list(SETS["judge"]["kp"], SETS["judge"]["gt"])
    vlist = [("m0", None), ("m1", chosen_thr["m1"]), ("m2", None), ("m3", chosen_thr["m3"])]
    per, miss = run_jobs([("judge", k, s, vlist, work, thr_fast) for k in ("static", "pan", "zoom") for s in seqs], n_proc)
    jp = per.get("judge", {})
    summ = {k: summarize_kind(jp[k], chosen) for k in ("static", "pan", "zoom")}
    out["judge"] = dict(n_seqs=len(seqs), excluded=excl, missing=miss, summary=summ, verdict=verdict(summ),
                        per_seq={k: {s: dict(meta=r["meta"], **{v: r["metrics"][vk] for v, vk in chosen.items()}) for s, r in jp[k].items()} for k in jp})
    return out


def ref_mads_seq(args):
    """참고: MADS 시퀀스 하나 (고정 카메라, C0)에서 변형들의 디딤·미끄러짐·높이"""
    name, gx, bgp, variants = args
    import s22_hybrid as hy
    import s50_mads_eval as s50
    import s85_drift_eval as s85
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mocap"))
    import postprocess
    g = np.load(DATA_DIR / "mads_gt" / f"{name}.npz")
    gt = s50.interp_nan(g["kp3d"].astype(np.float64))
    n, fps = len(gt), s50.FPS
    frames, _ = s50.pp.provided_load(DATA_DIR / "mads_keypoints" / "C0" / f"{name}.npz")
    t = np.arange(frames.min(), frames.max() + 1)
    t = t[t < n]
    zz = np.load(gx, allow_pickle=True)
    src = np.asarray(zz["src_frames"], int)
    even = src % 2 == 0
    kk = src[even] // 2
    has = np.zeros(n, bool)
    has[kk[kk < n]] = True
    m = np.isin(t, frames) & g["valid"][t] & has[t]
    pos = np.zeros(n, int)
    pos[kk[kk < n]] = np.where(even)[0][kk < n]
    pt = pos[t]
    gt_c = s50.gt_foot_contact(gt, fps)[t] & m[:, None]
    consecutive = m.copy()
    consecutive[1:] &= m[:-1]
    consecutive[0] = False
    sig = s50.gt_signals(gt, fps)
    bg = dict(np.load(bgp, allow_pickle=True))
    mp = s85.mads_mp(name, src)
    out = {}
    for v, thr in variants:
        s = postprocess.solve(zz, mp, "c1", bg=bg, cam_contact=v, cam_thr=thr)
        Wk = s["world"][pt]
        c = fc.counts(s["contact"][pt], gt_c, m)
        p = fc.prf(c)
        out[v] = dict(contact=c, recall=p["recall"], precision=p["precision"], f1=p["f1"], static_ratio=float(s["static"].mean()),
                      foot_slide=hy.foot_slide(Wk[:, hy.ANKLES], gt_c, consecutive, fps),
                      height_rmse=ev.height_metrics(Wk[:, hy.HIPS, 1].mean(1), sig["pelvis_h"][t], m, [])["height_rmse"])
    return name, out


def ref_kick_seq(args):
    """참고: 발차기 영상 하나 (정답 없음). 고정 판정 비율과 디딤 비율"""
    gx, mp_path, bgp, variants = args
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mocap"))
    import postprocess
    zz = np.load(gx, allow_pickle=True)
    mp = postprocess.load_mediapipe(zz, mp_path if Path(mp_path).exists() else None)
    bg = dict(np.load(bgp, allow_pickle=True))
    out = dict(bg_shift_median=float(np.nanmedian(bg["bg_shift_pct"])), bg_sift=float((bg["bg_method"] == 1).mean()))
    for v, thr in variants:
        s = postprocess.solve(zz, mp, "c1", bg=bg, cam_contact=v, cam_thr=thr)
        out[v] = dict(static_ratio=float(s["static"].mean()), static_rot_ratio=float(s["static_rot"].mean()),
                      contact_ratio=float(s["contact"].mean()))
    return str(Path(gx).relative_to(DATA_DIR / "gemx_out")), out


def reference(work, gemx_taichi, n_proc):
    from concurrent.futures import ProcessPoolExecutor
    dst = RESULTS_DIR / "capture" / "mocap_cam_contact.json"
    res = json.load(open(dst, encoding="utf-8"))
    thr = res["tune"]["chosen_thr"]
    variants = [("m0", None), ("m1", thr["m1"]), ("m2", None), ("m3", thr["m3"])]
    names = [f"Kata_{s}" for s in ("F2", "F3", "F4", "N2", "N3", "P3")] + [f"Taichi_S{i}" for i in range(1, 7)]
    jobs = [(nm, (Path(gemx_taichi) if nm.startswith("Taichi") else DATA_DIR / "gemx_out" / "mads" / "C0") / f"{nm}_C0.npz",
             Path(work) / "bg" / "mads" / f"{nm}_C0.npz", variants) for nm in names]
    split_kp = {"train": "raw_keypoints", "test": "test_keypoints", "test2": "test2_keypoints"}
    kjobs, kmiss = [], []
    for gx in sorted((DATA_DIR / "gemx_out").glob("*/*/*.npz")):
        rel = gx.relative_to(DATA_DIR / "gemx_out")
        if rel.parts[0] not in split_kp:
            continue
        bgp = Path(work) / "bg" / "kicks" / rel
        if not bgp.exists():
            kmiss.append(str(rel))
            continue
        kjobs.append((gx, DATA_DIR / split_kp[rel.parts[0]] / rel.parts[1] / rel.name, bgp, variants))
    with ProcessPoolExecutor(n_proc) as ex:
        mads = dict(ex.map(ref_mads_seq, jobs))
        kicks = dict(ex.map(ref_kick_seq, kjobs))
    msum = {}
    for v, _ in variants:
        tot = {k: sum(mads[s][v]["contact"][k] for s in mads) for k in ("tp", "n_pred", "n_gt", "n")}
        msum[v] = dict(contact=fc.prf(tot), **{k: float(np.mean([mads[s][v][k] for s in mads if mads[s][v][k] is not None]))
                                                 for k in ("foot_slide", "height_rmse", "static_ratio")})
        if v != "m0":
            msum[v]["minus_m0"] = {k: ev.paired({s: mads[s]["m0"][k] for s in mads}, {s: mads[s][v][k] for s in mads})
                                   for k in ("recall", "f1", "foot_slide", "height_rmse")}
    ksum = {v: {k: float(np.mean([kicks[s][v][k] for s in kicks])) for k in ("static_ratio", "static_rot_ratio", "contact_ratio")} for v, _ in variants}
    res["reference"] = dict(mads=dict(summary=msum, per_seq=mads), kicks=dict(n=len(kicks), missing_bg=kmiss, summary=ksum, per_seq=kicks))
    json.dump(res, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(dict(mads=msum, kicks=ksum), ensure_ascii=False, indent=1)[:4000])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep-mp")
    p.add_argument("--kp-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--crops", default=None)
    p = sub.add_parser("eval")
    p.add_argument("--work", default="C:/3DMoCap/cam_work")
    p.add_argument("--proc", type=int, default=8)
    p.add_argument("--stage", choices=["tune", "judge", "all"], default="all")
    p = sub.add_parser("ref")
    p.add_argument("--work", default="C:/3DMoCap/cam_work")
    p.add_argument("--gemx-taichi", required=True)
    p.add_argument("--proc", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "ref":
        reference(a.work, a.gemx_taichi, a.proc)
    if a.cmd == "prep-mp":
        prep_mp(a.kp_dir, a.out, a.crops)
    elif a.cmd == "eval":
        dst = RESULTS_DIR / "capture" / "mocap_cam_contact.json"
        old = json.load(open(dst, encoding="utf-8")) if dst.exists() else {}
        res = evaluate_all(a.work, a.proc, a.stage, old)
        old.update(res)
        json.dump(old, open(dst, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        if "judge" in res:
            figure(old, RESULTS_DIR / "figures" / "mocap_cam_contact.png")
            print(json.dumps(res["judge"]["verdict"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
