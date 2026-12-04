"""실험 U: 트랙 이어 붙이기(--stitch) 전후 표를 만든다.

전 = data/*_keypoints_hmr (실험 T), 후 = data/*_keypoints_hmr_v3 (U).
영상마다 s24와 같은 어긋난 프레임 비율, s18과 같은 MediaPipe 대비 축 상관(엉덩이 기준 3D, 몸 18관절)과 평균 거리,
보간으로 남은 프레임(measured=False)과 그 프레임 중 어긋난 프레임 수를 적는다.
measured 는 v3 npz에 있으면 그것을 쓰고(다시 돌린 영상), 없으면 고르기 로그의 빈 구간을 쓴다(아무것도 이어 붙이지 않은 영상).

사용: python scripts/s28_stitch_table.py --log results/track_select/track_select_stitch.csv --out results/track_select/stitch.md
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from s24_track_mismatch import mismatch

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ["raw_keypoints", "test_keypoints", "test2_keypoints"]
TARGETS = ["rERjXT_2xTo_54-79.0", "RlxAAeqyAmA_38-52.0", "RHvPB8NLPsg_8-17.0"]


def bad_frames(mp_img, hmr_img, thr=0.5):
    """s24와 같은 판정을 프레임마다: (어긋남 bool, 셀 수 있는 프레임 bool)"""
    n = min(len(mp_img), len(hmr_img))
    a, b = mp_img[:n, :, :2].astype(float), hmr_img[:n, :, :2].astype(float)
    ok = (np.abs(a).sum((1, 2)) > 0) & (np.abs(b).sum((1, 2)) > 0) & np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
    body = np.linalg.norm((a[:, 11] + a[:, 12]) / 2 - (a[:, 27] + a[:, 28]) / 2, axis=1)
    d = np.linalg.norm((a[:, 23] + a[:, 24]) / 2 - (b[:, 23] + b[:, 24]) / 2, axis=1)
    with np.errstate(invalid="ignore"):
        return (d > thr * body) & ok, ok


def rows_to_seq(d):
    out = {}
    for f in np.unique(d[:, 0]):
        r = d[d[:, 0] == f]
        if len(r) == 33:
            out[int(f)] = r[np.argsort(r[:, 1]), 2:5]
    return out


def pose_compare(mp_npz, hmr_npz):
    """s18과 같은 값: 같은 프레임의 몸 18관절(11~28), 축마다 상관과 평균 거리(mm)"""
    a, b = rows_to_seq(np.asarray(hmr_npz["data"], float)), rows_to_seq(np.asarray(mp_npz["data"], float))
    common = sorted(set(a) & set(b))
    if len(common) <= 10:
        return None, None
    A = np.stack([a[f] for f in common])[:, 11:29]
    B = np.stack([b[f] for f in common])[:, 11:29]
    return [float(np.corrcoef(A[..., c].ravel(), B[..., c].ravel())[0, 1]) for c in range(3)], float(np.linalg.norm(A - B, axis=2).mean() * 1000)


def runs(idx):
    out = []
    for f in idx:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([int(f), int(f)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="gvhmr_batch.py --select --stitch 의 track_select.csv")
    ap.add_argument("--before", default="_hmr")
    ap.add_argument("--after", default="_hmr_v3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default=None, help="영상별 숫자 csv")
    a = ap.parse_args()
    log = {}
    with open(a.log, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            log[Path(r["video"].replace("\\", "/")).stem] = r
    rows = []
    for sp in SPLITS:
        for f in sorted((ROOT / "data" / (sp + a.after)).glob("*/*.npz")):
            mp_path = ROOT / "data" / sp / f.parent.name / f.name
            pre_path = ROOT / "data" / (sp + a.before) / f.parent.name / f.name
            mp, post, pre = np.load(mp_path, allow_pickle=True), np.load(f, allow_pickle=True), np.load(pre_path, allow_pickle=True)
            r0, _ = mismatch(mp["image"], pre["image"])
            r1, n = mismatch(mp["image"], post["image"])
            c0, d0 = pose_compare(mp, pre)
            c1, d1 = pose_compare(mp, post)
            lg = log.get(f.stem, {})
            st = json.loads(lg["stitch"]) if lg.get("stitch") else {"gaps": [], "used": [], "rejected": [], "interp": 0}
            total = len(post["image"])
            if "measured" in post.files:
                meas = np.ones(total, bool)
                fr = post["frames"].astype(int)
                k = fr < total
                meas[fr[k]] = post["measured"][k]
            else:
                meas = np.ones(total, bool)
                for g0, g1 in st["gaps"]:
                    meas[g0:g1 + 1] = False
            bad, ok = bad_frames(mp["image"], post["image"])
            nb = len(bad)
            unmeas_bad = int((bad & ~meas[:nb]).sum())
            rows.append(dict(split=sp, cls=f.parent.name, video=f.stem, before=r0, after=r1, frames=n,
                             corr_before=c0, corr_after=c1, mm_before=d0, mm_after=d1,
                             used=st["used"], rejected=st["rejected"], interp=int((~meas).sum()),
                             bad_after=int(bad.sum()), bad_unmeasured=unmeas_bad,
                             bad_runs=runs(np.where(bad)[0]), unmeas_runs=runs(np.where(~meas)[0]),
                             rerun="measured" in post.files))
    fmt = lambda c: "-" if c is None else " / ".join(f"{x:.2f}" for x in c)
    mm = lambda x: "-" if x is None else f"{x:.0f}"
    L = ["# 실험 U: 트랙 이어 붙이기 전후 (s24 어긋난 프레임 비율, s18 축 상관·평균 거리)", "",
         f"전 = data/*_keypoints{a.before} (실험 T), 후 = data/*_keypoints{a.after} (U). 고르기 로그: `{Path(a.log).name}`", "",
         "## 대상 세 영상", "",
         "| 영상 | 어긋난 프레임 전 → 후 | 축 상관 x / y / z 전 → 후 | 평균 거리 전 → 후 (mm) | 이어 붙인 트랙 | 보간 프레임 | 후에 어긋난 프레임 중 보간 프레임 |",
         "|---|---|---|---|---|---|---|"]
    by = {r["video"]: r for r in rows}
    for v in TARGETS:
        r = by.get(v)
        if r is None:
            continue
        used = ", ".join(f"{u['id']}({u['frames']})" for u in r["used"]) or "없음"
        L.append(f"| {v} | {r['before']:.1%} → {r['after']:.1%} | {fmt(r['corr_before'])} → {fmt(r['corr_after'])} | "
                 f"{mm(r['mm_before'])} → {mm(r['mm_after'])} | {used} | {r['interp']} | {r['bad_unmeasured']}/{r['bad_after']} |")
    L += ["", "## 다시 돌린 영상 전체 (다른 트랙을 이어 붙인 영상)", "",
          "| 나눔 | 영상 | 어긋난 프레임 전 → 후 | 평균 거리 전 → 후 (mm) | 이어 붙인 트랙(프레임 수, 겹침 비율) | 버린 후보(비율) | 보간 프레임 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r["used"]:
            continue
        used = ", ".join(f"{u['id']}({u['frames']}, {u['ratio']:.2f})" for u in r["used"])
        rej = ", ".join(f"{x['id']}({x['ratio']:.2f})" for x in r["rejected"]) or "-"
        L.append(f"| {r['split'].replace('_keypoints', '')} | {r['video']} | {r['before']:.1%} → {r['after']:.1%} | "
                 f"{mm(r['mm_before'])} → {mm(r['mm_after'])} | {used} | {rej} | {r['interp']} |")
    keep = [r for r in rows if r["video"] != "VGdFB19ILq8_0-10.0"]
    L += ["", "## 전체 요약 (제외 영상 VGdFB19ILq8 뺀 33개)", "",
          f"- 평균 어긋난 비율: {np.mean([r['before'] for r in keep]):.1%} → {np.mean([r['after'] for r in keep]):.1%}",
          f"- 10%를 넘는 영상: {sum(r['before'] > 0.1 for r in keep)}개 → {sum(r['after'] > 0.1 for r in keep)}개 "
          f"({', '.join(r['video'] for r in keep if r['after'] > 0.1) or '없음'})",
          f"- 어긋난 비율이 5%p 넘게 늘어난 영상: {', '.join(r['video'] for r in keep if r['after'] - r['before'] > 0.05) or '없음'}",
          "", "## 대상 영상의 남은 어긋난 구간과 보간 구간 (프레임 번호)", ""]
    for v in TARGETS:
        r = by.get(v)
        if r is None:
            continue
        L.append(f"- {v}: 어긋난 구간 {r['bad_runs'] or '없음'}, 보간 구간 {r['unmeas_runs'] or '없음'}, 버린 후보 "
                 + (", ".join(f"트랙 {x['id']} (빈 구간 {x['gap']}, {x['frames']}프레임, 비율 {x['ratio']:.2f})" for x in r["rejected"]) or "없음"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "class", "video", "mismatch_before", "mismatch_after", "frames", "mm_before", "mm_after", "interp", "bad_after", "bad_unmeasured", "rerun"])
            for r in rows:
                w.writerow([r["split"], r["cls"], r["video"], round(r["before"], 4), round(r["after"], 4), r["frames"],
                            None if r["mm_before"] is None else round(r["mm_before"], 1), None if r["mm_after"] is None else round(r["mm_after"], 1),
                            r["interp"], r["bad_after"], r["bad_unmeasured"], r["rerun"]])


if __name__ == "__main__":
    main()
