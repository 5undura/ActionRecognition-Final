"""
[61단계] GEM-X 사람 고르기 평가: 발차기 영상의 어긋남 비율 전후, AIST++ 30시퀀스 (a)(b)(c) MPJPE (docs/mocap/mocap_gemx_select.md)

1. 발차기: data/gemx_out/sel/{train,test,test2}/<클래스>/*.npz (s60 + gemx_batch --boxes-from)를 s28의 convert(MediaPipe 프레임만)로
   data/{raw,test,test2}_keypoints_gemx_sel/ 에 바꾸고, s24의 mismatch로 기존(_gemx)과 새것(_gemx_sel)을 잰다.
   20%를 넘는 영상 수와 평균. 20%를 넘게 남은 영상은 어긋난 프레임 구간을 적는다.
2. AIST++ c01: (a) data/gemx_out/aist (기존), (b) data/gemx_out/aist_coco (COCO YOLOX, 넓이 규칙), (c) data/gemx_out/aist_sel
   (COCO YOLOX + 고르기 + 잇기)를 s28로 33관절로 바꾸고 s40의 prepare, s20의 measure로 MPJPE·PA-MPJPE (s17과 같은 정의).
   짝 차이는 s17의 paired (시퀀스 부트스트랩 95% 구간).
2b. 추가 확인(파일 재다운로드): data/gemx_out/recheck/{train,test,test2} (새 파일, 기존 설정 (a))의 어긋남 비율을 실험 E 값과 비교.
    7개 모두 차이 5%p 이내이고 20% 기준 분류가 같으면 재현.
3. 처리 시간: s60의 person_track.csv(검출), gemx_batch의 log.csv.
s17, s20, s24, s28, s40은 고치지 않고 불러 쓴다.
출력: results/capture/gemx_select.json, gemx_select.md, results/gemx_track_mismatch_sel.csv
사용: python s61_gemx_select_eval.py
"""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

import s17_gt_eval as ev
import s20_two_view as s20
import s24_track_mismatch as s24
import s28_gemx_to_mediapipe as s28
import s40_view_eval as vw
from common import DATA_DIR, RESULTS_DIR

SPLIT_DIR = {"train": "raw_keypoints", "test": "test_keypoints", "test2": "test2_keypoints"}
VARIANTS = {"a": "gemx_out/aist", "b": "gemx_out/aist_coco", "c": "gemx_out/aist_sel"}
NAMES = {"a": "(a) 기존 (HumanArt, 넓이)", "b": "(b) COCO YOLOX, 넓이", "c": "(c) COCO YOLOX + 고르기 + 잇기"}
THR = 0.2


def bad_frames(mp_img, hmr_img, thr=0.5):
    """s24.mismatch와 같은 계산으로 프레임별 어긋남(bool)과 셀 수 있는 프레임(bool)"""
    n = min(len(mp_img), len(hmr_img))
    a, b = mp_img[:n, :, :2].astype(float), hmr_img[:n, :, :2].astype(float)
    ok = (np.abs(a).sum((1, 2)) > 0) & (np.abs(b).sum((1, 2)) > 0)
    ok &= np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
    hip_a, hip_b = (a[:, 23] + a[:, 24]) / 2, (b[:, 23] + b[:, 24]) / 2
    body = np.linalg.norm((a[:, 11] + a[:, 12]) / 2 - (a[:, 27] + a[:, 28]) / 2, axis=1)
    with np.errstate(invalid="ignore"):
        bad = np.linalg.norm(hip_a - hip_b, axis=1) > thr * body
    return bad & ok, ok


def runs(mask):
    out, t = [], 0
    while t < len(mask):
        if mask[t]:
            s = t
            while t < len(mask) and mask[t]:
                t += 1
            out.append((s, t - 1))
        else:
            t += 1
    return out


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8"))) if Path(p).exists() else []


def kicks():
    src = DATA_DIR / "gemx_out" / "sel"
    tracks = {Path(r["video"]).stem: r for r in read_csv(DATA_DIR / "gemx_boxes" / "sel" / "person_track.csv")}
    rows = []
    for sp, kdir in SPLIT_DIR.items():
        for p in sorted((src / sp).rglob("*.npz")):
            cls = p.parent.name
            ref = DATA_DIR / kdir / cls / (p.stem + ".npz")
            save, info = s28.convert(p, ref, match=True)
            dst = DATA_DIR / f"{kdir}_gemx_sel" / cls / (p.stem + ".npz")
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, **save)
            mp = np.load(ref)["image"]
            old_p = DATA_DIR / f"{kdir}_gemx" / cls / (p.stem + ".npz")
            r_old, n_old = s24.mismatch(mp, np.load(old_p)["image"]) if old_p.exists() else (float("nan"), 0)
            r_new, n_new = s24.mismatch(mp, save["image"])
            bad, ok = bad_frames(mp, save["image"])
            assert abs(bad[ok].mean() - r_new) < 1e-9 if ok.any() else True
            t = tracks.get(p.stem, {})
            rows.append(dict(split=kdir, cls=cls, video=p.stem, before=round(r_old, 4), after=round(r_new, 4), frames_before=n_old,
                             frames_after=n_new, n_tracks=t.get("n_tracks"), changed=t.get("changed"), area_ratio=t.get("area_ratio"),
                             sel_ratio=t.get("sel_ratio"), stitched_frames=t.get("stitched_frames"), interp_frames=t.get("interp_frames"),
                             bad_runs=";".join(f"{a}-{b}" for a, b in runs(bad) if b - a >= 4) if r_new > THR else ""))
            print(f"[kick] {kdir:16s} {p.stem:28s} {r_old:6.1%} → {r_new:6.1%}", flush=True)
    return rows


def recheck():
    src = DATA_DIR / "gemx_out" / "recheck"
    old = {r["video"]: float(r["mismatch"]) for r in read_csv(RESULTS_DIR / "gemx_track_mismatch.csv")}
    rows = []
    for sp, kdir in SPLIT_DIR.items():
        for p in sorted((src / sp).rglob("*.npz")):
            ref = DATA_DIR / kdir / p.parent.name / (p.stem + ".npz")
            save, _ = s28.convert(p, ref, match=True)
            r, n = s24.mismatch(np.load(ref)["image"], save["image"])
            e = old.get(p.stem, float("nan"))
            rows.append(dict(video=p.stem, exp_e=e, new_file_a=round(r, 4), diff=round(r - e, 4), frames=n,
                             same_side=bool((r > THR) == (e > THR))))
            print(f"[recheck] {p.stem:28s} E {e:6.1%} / 새 파일 (a) {r:6.1%}", flush=True)
    ok = bool(rows) and all(abs(x["diff"]) <= 0.05 and x["same_side"] for x in rows)
    return dict(rows=rows, reproduced=ok, n=len(rows))


def aist(tmp):
    seqs = (DATA_DIR / "aist_gt" / "subset.txt").read_text().split()
    kp, gt = DATA_DIR / "aist_keypoints" / "fps30", DATA_DIR / "aist_gt"
    per = {v: {} for v in VARIANTS}
    for v, src in VARIANTS.items():
        hdir = tmp / v
        hdir.mkdir(parents=True, exist_ok=True)
        for seq in seqs:
            p = DATA_DIR / src / (seq.replace("_cAll_", "_c01_") + ".npz")
            if not p.exists():
                continue
            save, _ = s28.convert(p, kp / f"{seq}.npz")
            np.savez_compressed(hdir / f"{seq}.npz", **save)
            ctx = vw.prepare(seq, kp, gt, hdir)
            m = ctx["det"] & ctx["hmr_has"]
            val, fr = s20.measure(ctx, ctx["hmr"], m)
            per[v][seq] = vw.seq_vals(val, fr, m)
        print(f"[aist] {v}: {len(per[v])}개", flush=True)
    summ = {}
    for v in VARIANTS:
        summ[v] = {k: float(np.mean([per[v][s][k] for s in per[v]])) for k in ("mpjpe_cam", "pa_mpjpe")} if per[v] else {}
        summ[v]["n"] = len(per[v])
    pairs = {}
    for x, y in (("a", "b"), ("a", "c"), ("b", "c")):
        if not (per[x] and per[y]):
            continue
        for k in ("mpjpe_cam", "pa_mpjpe"):
            pairs[f"{y}-{x}_{k}"] = ev.paired({s: per[x][s][k] for s in per[x]}, {s: per[y][s][k] for s in per[y]})
    return per, summ, pairs


def times():
    out = {}
    for name in ("aist_sel", "sel"):
        r = read_csv(DATA_DIR / "gemx_boxes" / name / "person_track.csv")
        if r:
            fr = sum(int(x["frames"]) for x in r)
            sec = sum(float(x["detect_sec"]) for x in r)
            out[f"s60_{name}"] = dict(videos=len(r), frames=fr, sec=round(sec), sec_per_frame=round(sec / fr, 3),
                                      changed=sum(int(x["changed"]) for x in r), stitched_videos=sum(int(x["stitched_frames"]) > 0 for x in r))
    for name in ("aist", "aist_coco", "aist_sel", "sel"):
        logs = list((DATA_DIR / "gemx_out" / name).glob("log.csv")) if name.startswith("aist") else \
            [DATA_DIR / "gemx_out" / name / "log.csv"]
        r = [x for p in logs for x in read_csv(p)]
        if r:
            fr = sum(int(x["frames"]) for x in r)
            sec = sum(float(x["seconds"]) for x in r)
            out[f"gemx_{name}"] = dict(videos=len(r), frames=fr, sec=round(sec), sec_per_frame=round(sec / fr, 3),
                                       peak_vram_gb=max(float(x["peak_vram_gb"]) for x in r), gpu=r[0]["gpu"])
    return out


def fmt(p):
    return f"{p['mean']:+.2f} [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}] (n={p['n']})"


def write_md(res, path):
    L = ["# GEM-X 사람 고르기와 추적 잇기 (s60 + gemx_batch --boxes-from)", "", "계획과 기록: `docs/mocap/mocap_gemx_select.md`.", ""]
    k = res["kicks"]
    L += [f"## 발차기 {k['n']}개 영상: s24 어긋남 비율", "",
          f"- 20% 넘는 영상: 기존 {k['over_before']}개 → 고르기 {k['over_after']}개. 평균 {k['mean_before']:.1%} → {k['mean_after']:.1%}.",
          f"- 주 기준(20% 넘는 영상 0~1개, 평균 감소): {'맞음' if k['pass'] else '아님'}", "",
          "| split | 클래스 | 영상 | 기존 | 고르기 | 트랙 수 | 넓이와 다른 트랙 | 이은 프레임 | 보간 프레임 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["kick_rows"]:
        L.append(f"| {r['split']} | {r['cls']} | {r['video']} | {r['before']:.1%} | {r['after']:.1%} | {r['n_tracks']} | {r['changed']} | "
                 f"{r['stitched_frames']} | {r['interp_frames']} |")
    left = [r for r in res["kick_rows"] if r["after"] > THR]
    if left:
        L += ["", "20%를 넘게 남은 영상 (어긋난 프레임 구간, MediaPipe 프레임 번호, 5프레임 이상):", ""]
        L += [f"- {r['video']}: {r['bad_runs']}" for r in left]
    rc = res["recheck"]
    if rc["n"]:
        L += ["", "## 추가 확인: 새로 받은 파일로 기존 설정 (a)", "", "| 영상 | 실험 E | 새 파일 (a) | 차이 |", "|---|---|---|---|"]
        L += [f"| {x['video']} | {x['exp_e']:.1%} | {x['new_file_a']:.1%} | {x['diff']*100:+.1f}%p |" for x in rc["rows"]]
        L += ["", f"- 재현(7개 모두 5%p 이내, 20% 기준 분류 같음): {'맞음' if rc['reproduced'] else '아님'}"]
    a = res["aist"]
    L += ["", "## AIST++ 30시퀀스 (c01) [mm]", "", "| 방법 | MPJPE | PA-MPJPE | n |", "|---|---|---|---|"]
    for v in VARIANTS:
        if a["summary"][v].get("n"):
            L.append(f"| {NAMES[v]} | {a['summary'][v]['mpjpe_cam']:.2f} | {a['summary'][v]['pa_mpjpe']:.2f} | {a['summary'][v]['n']} |")
    L += [""]
    for key, label in (("b-a", "(b) − (a) 검출기만"), ("c-a", "(c) − (a) 전체"), ("c-b", "(c) − (b) 고르기·잇기만")):
        if f"{key}_mpjpe_cam" in a["pairs"]:
            L.append(f"- {label}: MPJPE {fmt(a['pairs'][f'{key}_mpjpe_cam'])}, PA-MPJPE {fmt(a['pairs'][f'{key}_pa_mpjpe'])}")
    L += [f"- R1 ((c) − (a) 상한 ≤ +1mm): {res['verdict']['R1']}", f"- R2 ((b) − (a) 상한 ≤ +1mm): {res['verdict']['R2']}", "",
          "## 처리 시간", ""]
    for name, t in res["times"].items():
        L.append(f"- {name}: " + ", ".join(f"{kk} {vv}" for kk, vv in t.items()))
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    rows = kicks()
    with tempfile.TemporaryDirectory() as td:
        per, summ, pairs = aist(Path(td))
    before = [r["before"] for r in rows]
    after = [r["after"] for r in rows]
    kick = dict(n=len(rows), over_before=sum(x > THR for x in before), over_after=sum(x > THR for x in after),
                mean_before=float(np.mean(before)), mean_after=float(np.mean(after)))
    kick["pass"] = bool(kick["over_after"] <= 1 and kick["mean_after"] < kick["mean_before"])
    verdict = {}
    for name, key in (("R1", "c-a_mpjpe_cam"), ("R2", "b-a_mpjpe_cam")):
        verdict[name] = ("맞음" if pairs[key]["ci"][1] <= 1.0 else "아님") if key in pairs and pairs[key]["n"] else "없음"
    res = dict(recheck=recheck(), kicks=kick, kick_rows=rows, aist=dict(summary=summ, pairs=pairs, per_seq=per), verdict=verdict, times=times())
    out = RESULTS_DIR / "capture"
    out.mkdir(parents=True, exist_ok=True)
    (out / "gemx_select.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    write_md(res, out / "gemx_select.md")
    with open(RESULTS_DIR / "gemx_track_mismatch_sel.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(kicks=kick, aist=summ, verdict=verdict), ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
