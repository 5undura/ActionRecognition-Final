"""
[86단계] 디딤 판정 재현율 올리기: C3 = C1 ∪ GEM-X 접촉 확률 (docs/mocap/mocap_contact_recall.md)

평가는 s85_drift_eval 의 eval_seq(AIST++), mads_seq(MADS)를 그대로 쓴다. 변형은 (경로, τ, ε, 디딤 판정, C3 문턱).
GEM-X 접촉 로짓: AIST++ 는 data/gemx_contact/<세트>/ (s70_gemx_contact.py), MADS 는 --gemx-mads 폴더의 npz 안 (gemx_batch --save-contact).

  tune   : AIST++ 처음 30 에서 C3 문턱 p 고르기 (C1 정밀도 − 0.05 이상 중 발 미끄러짐 평균 최소, 0.1cm/s 안이면 큰 p)
  judge  : AIST++ 새 30, 점프 20, MADS 12 에서 C3(고른 p) − C1, 경로는 둘 다 P0
  stage2 : (참고, 9절) 경로 P4(τ 2초, ε 0) + C3 − P0 + C3. 배경 파일 <work>/bg/... 필요
  verdict: 판정 조건 표
출력: results/capture/mocap_contact_recall.json
사용:
  python s86_contact_recall.py tune --proc 8
  python s86_contact_recall.py judge --gemx-mads <폴더> --work C:/3DMoCap/cam_work --proc 8
  python s86_contact_recall.py stage2 --gemx-mads <폴더> --work C:/3DMoCap/cam_work --proc 8
  python s86_contact_recall.py verdict
"""
import argparse
import json
from pathlib import Path

import numpy as np

import s17_gt_eval as ev
import s70_foot_contact as fc
import s85_drift_eval as e
from common import DATA_DIR, RESULTS_DIR

P_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]
DST = RESULTS_DIR / "capture" / "mocap_contact_recall.json"
KEYS = ["recall", "precision", "foot_slide", "traj_rmse", "drift_end", "height_rmse", "mpjpe"]
C1 = ("p0", None, None, "c1", None)


def c3(p, path=("p0", None, None)):
    return tuple(path) + ("c3", p)


def load():
    return json.load(open(DST, encoding="utf-8")) if DST.exists() else {}


def save(res):
    DST.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(DST, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def flat(r):
    """eval_seq 결과 하나 → 지표 dict (정밀도·재현율은 시퀀스 값, 묶음 값은 cnt 로 따로)"""
    c = r["cnt"]
    o = {k: r.get(k) for k in KEYS if k in r}
    o["recall"] = c["tp"] / c["n_gt"] if c["n_gt"] else None
    o["precision"] = c["tp"] / c["n_pred"] if c["n_pred"] else None
    o["cnt"] = c
    return o


def has_prob(set_name, seq):
    name = seq.replace("_cAll_", "_c01_")
    return (DATA_DIR / "gemx_contact" / set_name / f"{name}.npz").exists()


def run_aist(set_name, variants, work, n_proc):
    seqs = e.seqs_of(set_name)[0]
    missing = [s for s in seqs if not has_prob(set_name, s)]
    if missing:
        raise SystemExit(f"{set_name}: 접촉 로짓 없는 시퀀스 {len(missing)}개 (data/gemx_contact/{set_name}). s70_gemx_contact.py 로 먼저 만든다: {missing[:3]}")
    rows = e.run_eval([(set_name, s, variants, work) for s in seqs], n_proc).get(set_name, {})
    return {s: {k: flat(v) for k, v in r.items() if "@" in k} for s, r in rows.items()}


def run_mads(variants, gemx_mads, work, n_proc):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(nm, Path(gemx_mads) / f"{nm}_C0.npz", Path(work) / "bg" / "mads" / f"{nm}_C0.npz", variants) for nm in e.MADS_NAMES]
    for _, gx, _, _ in jobs:
        z = np.load(gx, allow_pickle=True)
        if "static_conf_logits" not in z.files:
            raise SystemExit(f"{gx}: 접촉 로짓 없음 (gemx_batch --save-contact 로 다시 돌린다)")
    with ProcessPoolExecutor(n_proc) as ex:
        return {nm: {k: flat(v) for k, v in r.items() if "@" in k} for nm, r in ex.map(e._mads_job, jobs)}


def pooled(rows, k):
    c = {q: sum(r[k]["cnt"][q] for r in rows.values()) for q in ("tp", "n_pred", "n_gt", "n")}
    return fc.prf(c)


def compare(rows, base, var):
    col = lambda k, m: {s: r[k][m] for s, r in rows.items()}  # noqa: E731
    o = dict(n=len(rows), pooled={"base": pooled(rows, base), "var": pooled(rows, var)}, means={}, minus_base={})
    for m in KEYS:
        for tag, k in (("base", base), ("var", var)):
            v = [x for x in col(k, m).values() if x is not None]
            o["means"].setdefault(tag, {})[m] = float(np.mean(v)) if v else None
        o["minus_base"][m] = ev.paired(col(base, m), col(var, m))
    return o


def tune(work, n_proc):
    res = load()
    variants = [C1] + [c3(p) for p in P_GRID]
    rows = run_aist("aist", variants, work, n_proc)
    k1 = e.vkey(*C1)
    base_p = pooled(rows, k1)
    grid = {}
    for p in P_GRID:
        k = e.vkey(*c3(p))
        grid[str(p)] = dict(pooled=pooled(rows, k), foot_slide=float(np.mean([r[k]["foot_slide"] for r in rows.values()])))
    ok = [p for p in P_GRID if grid[str(p)]["pooled"]["precision"] >= base_p["precision"] - 0.05]
    if ok:
        best = min(grid[str(p)]["foot_slide"] for p in ok)
        chosen = max(p for p in ok if grid[str(p)]["foot_slide"] <= best + 0.1)
    else:
        chosen = max(P_GRID)
    res["tune"] = dict(n=len(rows), c1=dict(pooled=base_p, foot_slide=float(np.mean([r[k1]["foot_slide"] for r in rows.values()]))),
                       grid=grid, chosen_p=chosen, summary=compare(rows, k1, e.vkey(*c3(chosen))))
    save(res)
    print(json.dumps({k: v for k, v in res["tune"].items() if k != "summary"}, ensure_ascii=False, indent=1))


def judge(gemx_mads, work, n_proc):
    res = load()
    p = res["tune"]["chosen_p"]
    variants = [C1, c3(p)]
    k1, k3 = e.vkey(*C1), e.vkey(*c3(p))
    groups = {"aist_new": run_aist("aist_new", variants, work, n_proc), "aist_jump": run_aist("aist_jump", variants, work, n_proc),
              "mads": run_mads(variants, gemx_mads, work, n_proc)}
    res["judge"] = dict(p=p, summary={g: compare(rows, k1, k3) for g, rows in groups.items()},
                        per_seq={g: {s: {"c1": {m: r[k1].get(m) for m in KEYS}, "c3": {m: r[k3].get(m) for m in KEYS}} for s, r in rows.items()}
                                 for g, rows in groups.items()})
    res["verdict"] = verdict(res["judge"]["summary"])
    save(res)
    print(json.dumps(res["verdict"], ensure_ascii=False, indent=1))


def verdict(S):
    c = {}
    for g in ("aist_new", "aist_jump", "mads"):
        d, P = S[g]["minus_base"], S[g]["pooled"]
        c[f"{g}_recall_lower"] = d["recall"]["ci"][0]
        c[f"{g}_slide_upper"] = d["foot_slide"]["ci"][1]
        c[f"{g}_precision_drop"] = P["var"]["precision"] - P["base"]["precision"]
        c[f"{g}_traj_upper"] = d["traj_rmse"]["ci"][1]
        c[f"{g}_height_upper"] = d["height_rmse"]["ci"][1]
        c[f"{g}_mpjpe_mean"] = d["mpjpe"]["mean"]
    ok = all(c[f"{g}_recall_lower"] > 0 for g in ("aist_new", "aist_jump", "mads"))
    ok &= c["aist_new_slide_upper"] < 0 and c["mads_slide_upper"] < 0 and c["aist_jump_slide_upper"] <= 0.5
    ok &= all(c[f"{g}_precision_drop"] >= -0.05 for g in ("aist_new", "aist_jump", "mads"))
    ok &= all(c[f"{g}_traj_upper"] <= 1.0 and c[f"{g}_height_upper"] <= 0.2 and abs(c[f"{g}_mpjpe_mean"]) < 0.01
              for g in ("aist_new", "aist_jump", "mads"))
    return dict(conditions=c, passed=bool(ok))


def stage2(gemx_mads, work, n_proc):
    """참고 (docs/mocap/mocap_contact_recall.md 5절): P4(τ, ε 는 mocap_drift.json p4 값) + C3 − P0 + C3, 판정 기준은 s85 verdict 와 같다"""
    res = load()
    p = res["tune"]["chosen_p"]
    dr = json.load(open(RESULTS_DIR / "capture" / "mocap_drift.json", encoding="utf-8"))["p4"]
    base, var = c3(p), c3(p, ("p4", dr["tau"], dr["eps"]))
    kb, kv = e.vkey(*base), e.vkey(*var)
    groups = {"aist_new": run_aist("aist_new", [base, var], work, n_proc), "aist_jump": run_aist("aist_jump", [base, var], work, n_proc),
              "mads": run_mads([base, var], gemx_mads, work, n_proc)}
    long7 = {s.replace("_c01_", "_cAll_") for st in ("aist_new", "aist_jump") for s in e.LONG[st]}
    groups["long7"] = {s: r for g in ("aist_new", "aist_jump") for s, r in groups[g].items() if s in long7}
    S = {g: compare(rows, kb, kv) for g, rows in groups.items()}
    c = {}
    for g in ("long7", "mads"):
        c[f"{g}_traj_upper"] = S[g]["minus_base"]["traj_rmse"]["ci"][1]
    for g in ("aist_new", "aist_jump"):
        c[f"{g}_traj_upper"] = S[g]["minus_base"]["traj_rmse"]["ci"][1]
    for g in ("long7", "aist_new", "aist_jump", "mads"):
        d = S[g]["minus_base"]
        c[f"{g}_slide_upper"] = d["foot_slide"]["ci"][1]
        c[f"{g}_height_upper"] = d["height_rmse"]["ci"][1]
        c[f"{g}_mpjpe_mean"] = d["mpjpe"]["mean"]
    ok = c["long7_traj_upper"] < 0 and c["mads_traj_upper"] < 0 and c["aist_new_traj_upper"] <= 1 and c["aist_jump_traj_upper"] <= 1
    ok &= all(c[k] <= 1.0 for k in c if k.endswith("_slide_upper")) and all(c[k] <= 0.2 for k in c if k.endswith("_height_upper"))
    ok &= all(abs(c[k]) < 0.01 for k in c if k.endswith("_mpjpe_mean"))
    for g in ("aist_new", "aist_jump"):
        n_p4 = sum(1 for r in groups[g].values() if r[kv].get("traj_rmse") is not None)
        S[g]["n_with_path"] = n_p4
    res["stage2"] = dict(p=p, tau=dr["tau"], eps=dr["eps"], summary=S, conditions=c, passed=bool(ok))
    save(res)
    print(json.dumps(dict(conditions=c, passed=bool(ok)), ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tune", "judge", "stage2"):
        q = sub.add_parser(name)
        q.add_argument("--work", default="C:/3DMoCap/cam_work")
        q.add_argument("--proc", type=int, default=8)
        if name != "tune":
            q.add_argument("--gemx-mads", required=True)
    sub.add_parser("verdict")
    a = ap.parse_args()
    if a.cmd == "tune":
        tune(a.work, a.proc)
    elif a.cmd == "judge":
        judge(a.gemx_mads, a.work, a.proc)
    elif a.cmd == "stage2":
        stage2(a.gemx_mads, a.work, a.proc)
    else:
        res = load()
        res["verdict"] = verdict(res["judge"]["summary"])
        save(res)
        print(json.dumps(res["verdict"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
