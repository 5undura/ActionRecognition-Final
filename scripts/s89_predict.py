"""
[데모] 저장된 최종 모델로 새 입력을 예측한다 (다시 학습하지 않음).

입력은 둘 중 하나다.
  - 키포인트 npz (s1_extract_keypoints.py 형식). 저장소의 data/test_keypoints/<동작>/*.npz 를 그대로 쓸 수 있다.
  - 영상 파일 (mp4 등). s1_extract_keypoints.py 와 같은 설정으로 MediaPipe 좌표를 먼저 뽑는다.

하는 일 (s7_final.py 의 test 평가·타임라인과 같은 계산)
  1. 30프레임 윈도우, 간격 15로 자른다.
  2. checkpoints/<tag>_s42·s43·s44.pth 세 모델의 확률을 평균한다.
     앙상블 모델(checkpoints/<tag>.json 이 있으면)은 입력 종류 3개 × 시드 3개 = 9개 모델의 확률을 평균한다.
  3. 발차기 윈도우(발목이 엉덩이 아래 0.4m보다 높이 올라간 윈도우)만 평균해 영상 판정을 낸다.
  4. 프레임마다 예측을 results/predict/<tag>/timeline/<이름>.json 에 저장한다.
     s8_demo_overlay.py --from-predict 로 이 타임라인을 영상 위에 그릴 수 있다.
     실행할 때마다 이 폴더를 비우고 새로 쓴다. sources.csv에서 use=no 인 영상(제외한 test 영상)은 건너뛴다.

사용
  python s89_predict.py ../data/test_keypoints/*/*.npz          # test 9영상
  python s89_predict.py 내영상.mp4 --actual front_kick      # 정답을 알면 화면에 맞음·틀림 표시
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from common import CHECKPOINT_DIR, FINAL_ROOT, RESULTS_DIR, SEQ_LENGTH, model_input
from models import build_model
from s3_train import predict_probs
from s6_cv import SEEDS, kick_score
from s7_final import KICK, windows_with_frames

ROOT = Path(__file__).resolve().parent.parent


def to_npz(path):
    """영상이면 MediaPipe로 좌표를 뽑아 임시 npz로 저장하고 그 경로를 돌려준다."""
    if path.suffix == ".npz":
        return path
    import mediapipe as mp
    from s1_extract_keypoints import extract
    pose = mp.solutions.pose.Pose(
        static_image_mode=False, model_complexity=2, smooth_landmarks=True,
        enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    rows, st = extract(path, pose)
    pose.close()
    print(f"[MediaPipe] {path.name}: {st['frames']}프레임, 사람 검출률 {st['detection_rate']:.0%}")
    out = Path(tempfile.mkdtemp()) / f"{path.stem}.npz"
    np.savez(out, data=rows, image=st.pop("image"), fps=st["fps"], total_frames=st["frames"])
    return out


def load_models(tag):
    """(모델, 입력 종류) 목록. 앙상블이면 checkpoints/<tag>.json 의 입력마다 시드 3개씩"""
    man = CHECKPOINT_DIR / f"{tag}.json"
    inputs = json.load(open(man))["inputs"] if man.exists() else [None]
    models, names = [], None
    for seed in SEEDS:
        for inp in inputs:
            ck = torch.load(CHECKPOINT_DIR / (f"{tag}_{inp}_s{seed}.pth" if inp else f"{tag}_s{seed}.pth"),
                            map_location="cpu")
            names = sorted(ck["labels"], key=ck["labels"].get)
            kind = ck.get("input", "world")
            X0 = model_input(np.zeros((1, SEQ_LENGTH, 99), np.float32), kind)
            m = build_model(ck["model"], ck["num_classes"], frame_dim=X0.shape[2], seq_len=SEQ_LENGTH)
            m.load_state_dict(ck["state_dict"])
            models.append((m, kind))
    return models, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="키포인트 npz 또는 영상 파일")
    ap.add_argument("--tag", default="final_cnn_raw_kimodo")
    ap.add_argument("--actual", default=None, help="정답 클래스 (알면). 키포인트가 data/*/<동작>/ 아래 있으면 폴더 이름을 쓴다")
    a = ap.parse_args()

    models, names = load_models(a.tag)
    n_cls = len(names)
    out = RESULTS_DIR / "predict" / a.tag / "timeline"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):   # 예전 실행의 타임라인이 데모에 섞이지 않게
        old.unlink()
    excluded = {r["video_id"] for r in csv.DictReader(open(FINAL_ROOT / "sources.csv", encoding="utf-8")) if r.get("use") == "no"}
    for inp in a.inputs:
        p = Path(inp).resolve()
        if p.stem.rsplit("_", 1)[0] in excluded:
            print(f"{p.name}: sources.csv에서 제외한 영상(use=no)이라 건너뜀")
            continue
        actual = a.actual or (p.parent.name if p.parent.name in names else None)
        X, F = windows_with_frames(to_npz(p))
        if len(X) == 0:
            print(f"{p.name}: 사람이 잡힌 30프레임 구간이 없어 예측하지 못함")
            continue
        P = np.mean([predict_probs(m, model_input(X, k), torch.device("cpu")) for m, k in models], 0)[:, :n_cls]
        P = P / P.sum(1, keepdims=True)
        kick = kick_score(X) > KICK
        v = P[kick if kick.any() else slice(None)].mean(0)
        verdict = names[int(v.argmax())]

        frames = {}
        for pw, f0, kk in zip(P, F, kick):
            for f in range(f0, f0 + SEQ_LENGTH):
                frames.setdefault(int(f), []).append((pw, kk))
        tl = [dict(frame=f, kick=bool(any(k for _, k in frames[f])), idle=None,
                   probs=[round(float(x), 3) for x in np.mean([q for q, _ in frames[f]], 0)])
              for f in sorted(frames)]
        json.dump(dict(video=p.stem, actual=actual, names=names, frames=tl, verdict=verdict,
                       source=str(p)), open(out / f"{p.stem}.json", "w"), ensure_ascii=False)
        probs = "  ".join(f"{n} {x:.2f}" for n, x in zip(names, v))
        mark = "" if actual is None else ("  맞음" if actual == verdict else f"  틀림 (정답 {actual})")
        print(f"{p.name}: {verdict}  [{probs}]  발차기 윈도우 {int(kick.sum())}/{len(X)}{mark}")
    print(f"→ 타임라인: {out}")


if __name__ == "__main__":
    main()
