"""
[쓰지 않음] 12/9 데이터셋 변경 때 test2를 따로 두지 않고 test 9영상으로 합쳤다. sources.csv에 split=test2 줄이 없어서 이 스크립트는 지금 할 일이 없다.

[13단계] test2 평가: 모델을 확정한 뒤 처음 보는 새 영상으로 딱 한 번 평가

왜: 원래 test 8영상은 결정에 쓰지 않았지만 사후 확인까지 5번 봤다. 그래서 모델·설정을 모두 확정한 다음,
    학습·검증·test 어느 것과도 채널이 겹치지 않는 새 영상(test2)을 모아 한 번만 평가한다.
    test2 영상은 sources.csv에 split=test2로 미리 적어 두었고, 결과를 보고 모델이나 설정을 바꾸지 않는다.
평가: s7_final.py가 저장한 체크포인트(시드 3개)를 그대로 불러와, 발차기 윈도우 확률 평균으로 영상을 판정한다.
입력: data/test2_keypoints/<클래스>/*.npz (s0 → s1, 맥북에서)
결과: results/final/test2.json, results/final/test2.md
사용: python s13_test2.py final_mlp_raw_baseline final_cnn_raw final_cnn_raw_kimodo
"""
import json
import sys

import numpy as np
import torch

from common import CHECKPOINT_DIR, DATA_DIR, RESULTS_DIR, video_to_windows
from models import build_model
from s3_train import predict_probs
from s6_cv import SEEDS, kick_score
from s89_predict import load_models
from common import model_input

SHORT = {"front_kick": "앞차기", "roundhouse_kick": "돌려차기", "tornado_kick": "돌개차기"}


def load(tag, seed):
    ck = torch.load(CHECKPOINT_DIR / f"{tag}_s{seed}.pth", map_location="cpu")
    m = build_model(ck["model"], ck["num_classes"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    names = [k for k, _ in sorted(ck["labels"].items(), key=lambda kv: kv[1])]
    return m, names, ck


def main():
    tags = sys.argv[1:] or ["final_mlp_raw_baseline", "final_cnn_raw", "final_cnn_raw_kimodo", "final_cnn_xy_ens"]
    files = sorted((DATA_DIR / "test2_keypoints").glob("*/*.npz"))
    if not files:
        raise SystemExit("data/test2_keypoints가 비어 있음 → 맥북에서 s0_download_sources.py, s1_extract_keypoints.py --only test2")
    vids = []
    for p in files:
        X, _ = video_to_windows(p)
        vids.append(dict(name=p.stem, cls=p.parent.name, X=X, kick=kick_score(X) > -0.4))
    out = {"videos": [dict(name=v["name"], cls=v["cls"], windows=len(v["X"]), kick_windows=int(v["kick"].sum())) for v in vids]}
    lines = ["# test2 평가 (한 번만, 모델 확정 후)", "",
             "| 모델 | 발차기 윈도우 정답률 (클래스별) | 맞힌 영상 (3모델 평균 판정) |", "|---|---|---|"]
    detail = ["", "| 모델 | 영상 | 정답 | 판정 | 확률 (앞차기/돌려차기/돌개차기) |", "|---|---|---|---|---|"]
    for tag in tags:
        ms, names = load_models(tag)   # 앙상블이면 입력 3종 × 시드 3개 (s89_predict.py 와 같음)
        n_cls = len(names)
        res, per_cls = [], {n: [] for n in names}
        for v in vids:
            P = np.mean([predict_probs(m, model_input(v["X"], kd), torch.device("cpu")) for m, kd in ms], 0)[:, :n_cls]
            P = P / P.sum(1, keepdims=True)
            k = v["kick"] if v["kick"].any() else np.ones(len(P), bool)
            p = P[k].mean(0)
            c = names.index(v["cls"])
            per_cls[v["cls"]] += list(P[v["kick"]].argmax(1) == c) if v["kick"].any() else []
            res.append(dict(video=v["name"], actual=v["cls"], verdict=names[int(p.argmax())], probs=[round(float(x), 3) for x in p]))
            detail.append(f"| {tag} | {v['name']} | {SHORT[v['cls']]} | {SHORT[names[int(p.argmax())]]} | "
                          + " / ".join(f"{x:.2f}" for x in p) + " |")
        acc = {SHORT[n]: (round(float(np.mean(a)), 3) if a else None) for n, a in per_cls.items()}
        ok = sum(r["actual"] == r["verdict"] for r in res)
        out[tag] = dict(videos=res, kick_window_recall=acc, correct=ok, total=len(res))
        lines.append(f"| {tag} | " + ", ".join(f"{k} {v}" for k, v in acc.items() if v is not None) + f" | {ok} / {len(res)} |")
    (RESULTS_DIR / "final").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS_DIR / "final" / "test2.json", "w"), indent=1, ensure_ascii=False)
    (RESULTS_DIR / "final" / "test2.md").write_text("\n".join(lines + detail) + "\n", encoding="utf-8")
    print("\n".join(lines + detail))


if __name__ == "__main__":
    main()
