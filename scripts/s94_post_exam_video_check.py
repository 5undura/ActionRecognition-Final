"""평가 이후 분석 (12/19): 추정기 비교의 영상 단위 검증과 앞차기 영상 J9-r 분석. 다시 학습하지 않는다.

1) 5.6의 '입력 좌표를 GEM-X/GVHMR로 바꾸면 오른다'는 시드·겹 배정 흔들림(30쌍)만 본 것이다.
   여기서는 저장된 30번 평균 확률(results/cv/<tag>_preds.npz)로
   - 영상 단위 짝 부트스트랩 (클래스마다 영상을 복원 추출 1만 번, 난수 시드 0, s21b와 같은 방식)
   - 영상 하나 빼기 (23영상 각각을 빼고 차이를 다시 잼)
   를 한다. 실습실 PC에서 만든 예측은 영상 번호(g) 순서가 이 컴퓨터와 달라서,
   영상마다 발차기 높이(kick) 배열이 같은 영상끼리 맞춘다.
2) 앞차기 재현율이 낮은 이유로 5.2에 적은 J9-r(앞차기 발차기 윈도우 130개)을
   평가에서만 뺐을 때의 재현율·발차기 BA와, 영상별 관절 떨림(MediaPipe와 GEM-X 좌표)을 낸다.

사용: python s94_post_exam_video_check.py → results/analysis/post_exam_video_check.md, .json
"""
import json

import numpy as np

from common import DATA_DIR, RESULTS_DIR

PAIRS = [("E0_S_R0_mlp", "E_H1_mlp_gemx"), ("E0_S_R7_cnn", "E_H2_cnn_gemx"), ("E0_S_K1_synth", "E_H3_cnn_gemx_synth"),
         ("E0_S_R0_mlp", "T_H1_mlp_hmr"), ("E0_S_R7_cnn", "T_H2_cnn_hmr"), ("E0_S_K1_synth", "T_H3_cnn_hmr_synth")]
NAMES = {"E0_S_R0_mlp": "MLP", "E0_S_R7_cnn": "1D-CNN", "E0_S_K1_synth": "1D-CNN + Kimodo",
         "E_H1_mlp_gemx": "MLP GEM-X", "E_H2_cnn_gemx": "1D-CNN GEM-X", "E_H3_cnn_gemx_synth": "1D-CNN + Kimodo GEM-X",
         "T_H1_mlp_hmr": "MLP GVHMR", "T_H2_cnn_hmr": "1D-CNN GVHMR", "T_H3_cnn_hmr_synth": "1D-CNN + Kimodo GVHMR"}
FINAL9 = ["R0_mlp_raw", "R7_cnn_raw", "K1_synth_all"]   # 4장의 9번 실행 (이 컴퓨터 CPU)
N_BOOT = 10000
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]   # 어깨·팔꿈치·손목·엉덩이·무릎·발목


def load_xyg(ds):
    return [np.concatenate([np.load(DATA_DIR / ds / f"{k}_{s}.npy") for s in ("train", "val")]) for k in "Xyg"]


def main():
    X, y, g = load_xyg("dataset")
    n = len(y)
    ref = np.load(RESULTS_DIR / "cv" / "K1_synth_all_preds.npz")
    assert (ref["y"][:n] == y).all() and (ref["g"][:n] == g).all()
    kick = ref["kick"][:n]
    km = kick > -0.4

    def pred(tag):
        d = np.load(RESULTS_DIR / "cv" / f"{tag}_preds.npz")
        P, yy, gg, kk = d["P"][:n], d["y"][:n], d["g"][:n], d["kick"][:n]
        if (yy == y).all() and (gg == g).all():
            return P
        out = np.full_like(P, np.nan)
        for v in np.unique(g):
            m = g == v
            hit = [w for w in np.unique(gg) if (gg == w).sum() == m.sum() and np.allclose(kk[gg == w], kick[m], atol=1e-5)]
            assert len(hit) == 1, (tag, v, hit)
            out[m] = P[gg == hit[0]]
            assert (yy[gg == hit[0]] == y[m]).all()
        return out

    videos = [v for v in json.load(open(DATA_DIR / "dataset" / "videos.json", encoding="utf-8")) if v["split"] in ("train", "val")]
    short = {v["id"]: v["name"][:4] for v in videos}
    vs = [v["id"] for v in videos if (km & (g == v["id"])).any()]
    by_cls = [[v for v in vs if y[g == v][0] == c] for c in range(3)]
    tags = sorted({t for p in PAIRS for t in p}) + FINAL9
    hit = {t: pred(t).argmax(1) == y for t in tags}

    def pv(t):   # 영상마다 (맞힌 발차기 윈도우, 발차기 윈도우)
        return {v: (int(hit[t][km & (g == v)].sum()), int((km & (g == v)).sum())) for v in vs}
    PV = {t: pv(t) for t in tags}

    def ba(t, sel):
        r = []
        for ids in sel:
            h = sum(PV[t][v][0] for v in ids)
            tot = sum(PV[t][v][1] for v in ids)
            r.append(h / tot)
        return float(np.mean(r))

    rng = np.random.default_rng(0)
    draws = [[[c[i] for i in rng.integers(0, len(c), len(c))] for c in by_cls] for _ in range(N_BOOT)]
    out = {"estimator": {}, "j9r": {}}
    L = ["# 평가 이후 분석: 추정기 비교의 영상 단위 검증, 앞차기 영상 J9-r (s94_post_exam_video_check.py)", "",
         "다시 학습하지 않았다. 30번 평균 확률로 판정한 발차기 윈도우 BA라서 5.6 표의 30쌍 평균 차이와 값이 조금 다르다.", "",
         "## 1. 입력 좌표 교체의 영상 단위 검증", "",
         "| 비교 | 차이 (23영상) | 영상 부트스트랩 95% 구간 | 차이 > 0 비율 | 영상 하나 뺐을 때 최소 (뺀 영상) | 최대 (뺀 영상) |",
         "|---|---|---|---|---|---|"]
    for a, b in PAIRS:
        full = by_cls
        d0 = ba(b, full) - ba(a, full)
        d = np.array([ba(b, s) - ba(a, s) for s in draws])
        lo, hi = np.percentile(d, [2.5, 97.5])
        loo = [(ba(b, [[x for x in c if x != v] for c in full]) - ba(a, [[x for x in c if x != v] for c in full]), short[v]) for v in vs]
        mn, mx = min(loo), max(loo)
        out["estimator"][f"{a}->{b}"] = dict(diff=d0, lo=float(lo), hi=float(hi), p_pos=float((d > 0).mean()),
                                              loo_min=mn[0], loo_min_drop=mn[1], loo_max=mx[0], loo_max_drop=mx[1])
        L.append(f"| {NAMES[a]} → {NAMES[b]} | {d0:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {(d > 0).mean():.3f} | "
                 f"{mn[0]:+.3f} ({mn[1]}) | {mx[0]:+.3f} ({mx[1]}) |")

    L += ["", "영상별 발차기 윈도우 정답률 (30번 평균 확률)", "",
          "| 영상 | 클래스 | 발차기 윈도우 | " + " | ".join(NAMES[t] for t in ["E0_S_R7_cnn", "E_H2_cnn_gemx", "T_H2_cnn_hmr"]) + " |",
          "|---|---|---|---|---|---|"]
    cls = ["앞차기", "돌려차기", "돌개차기"]
    for c in range(3):
        for v in by_cls[c]:
            L.append(f"| {short[v]} | {cls[c]} | {PV['E0_S_R7_cnn'][v][1]} | " +
                     " | ".join(f"{PV[t][v][0] / PV[t][v][1]:.2f}" for t in ["E0_S_R7_cnn", "E_H2_cnn_gemx", "T_H2_cnn_hmr"]) + " |")

    # 2) J9-r
    j9 = [v for v in vs if short[v] == "J9-r"][0]
    Xg, yg, gg = load_xyg("dataset_gemx")
    assert (yg == y).all() and (gg == g).all()

    def jitter(A):   # 몸 관절 12개의 프레임 간 가속도 크기 평균 (30fps 기준 m/s², 대략)
        W = A.reshape(n, 30, 33, 3)[:, :, BODY]
        return np.linalg.norm(np.diff(W, 2, axis=1), axis=-1).mean((1, 2)) * 900

    def ankle_speed(A):   # 두 발목 중 빠른 쪽 속도의 윈도우 안 90백분위 (m/s)
        W = A.reshape(n, 30, 33, 3)
        sp = np.linalg.norm(np.diff(W[:, :, [27, 28]], axis=1), axis=-1).max(-1) * 30
        return np.percentile(sp, 90, axis=1)
    jm, jg, sm, sg = jitter(X), jitter(Xg), ankle_speed(X), ankle_speed(Xg)
    front_n = int((km & (y == 0)).sum())
    L += ["", "## 2. 앞차기 영상 J9-r", "",
          f"J9-r은 앞차기 발차기 윈도우 {front_n}개 중 {PV['K1_synth_all'][j9][1]}개다. 아래는 J9-r을 평가에서만 뺀 값이다 (학습은 그대로, 4장의 9번 평균 확률).", "",
          "| 모델 | 앞차기 재현율 (전체) | J9-r 뺌 | 발차기 BA (전체) | J9-r 뺌 | J9-r 정답률 |", "|---|---|---|---|---|---|"]
    for t in FINAL9:
        m = km & (y == 0)
        r_all, r_wo = hit[t][m].mean(), hit[t][m & (g != j9)].mean()
        b_all = np.mean([hit[t][km & (y == c)].mean() for c in range(3)])
        b_wo = np.mean([hit[t][km & (y == c) & (g != j9)].mean() for c in range(3)])
        out["j9r"][t] = dict(front_recall=float(r_all), front_recall_wo=float(r_wo), kick_ba=float(b_all), kick_ba_wo=float(b_wo),
                             j9r_acc=PV[t][j9][0] / PV[t][j9][1])
        L.append(f"| {t} | {r_all:.3f} | {r_wo:.3f} | {b_all:.3f} | {b_wo:.3f} | {PV[t][j9][0] / PV[t][j9][1]:.2f} |")

    rows = []
    L += ["", "영상별 좌표 떨림 (발차기 윈도우 중앙값). 떨림 = 몸 관절 12개 가속도 평균, 발목 속도 = 빠른 발목의 90백분위", "",
          "| 영상 | 클래스 | 조각 수 | MediaPipe 떨림 | GEM-X 떨림 | MediaPipe 발목 속도 (m/s) | GEM-X 발목 속도 | 최종 모델 정답률 |",
          "|---|---|---|---|---|---|---|---|"]
    seg = {v["id"]: v.get("segments") for v in videos}
    for c in range(3):
        for v in by_cls[c]:
            m = km & (g == v)
            r = [float(np.median(a[m])) for a in (jm, jg, sm, sg)]
            acc = PV["K1_synth_all"][v][0] / PV["K1_synth_all"][v][1]
            rows.append((short[v], c, r[0], acc))
            L.append(f"| {short[v]} | {cls[c]} | {seg[v]} | {r[0]:.1f} | {r[1]:.1f} | {r[2]:.1f} | {r[3]:.1f} | {acc:.2f} |")
    from scipy.stats import spearmanr
    rho, p = spearmanr([r[2] for r in rows], [r[3] for r in rows])
    rho2, p2 = spearmanr([r[2] for r in rows if r[0] != "J9-r"], [r[3] for r in rows if r[0] != "J9-r"])
    out["j9r"]["spearman_jitter_acc"] = dict(all=[float(rho), float(p)], without_j9r=[float(rho2), float(p2)])
    L += ["", f"영상 {len(rows)}개에서 MediaPipe 떨림과 최종 모델 정답률의 순위 상관: ρ = {rho:+.2f} (p = {p:.2f}), "
          f"J9-r을 빼면 ρ = {rho2:+.2f} (p = {p2:.2f})."]
    json.dump(out, open(RESULTS_DIR / "analysis" / "post_exam_video_check.json", "w"), indent=1)
    (RESULTS_DIR / "analysis" / "post_exam_video_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
