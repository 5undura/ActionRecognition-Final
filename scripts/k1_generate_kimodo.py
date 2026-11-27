"""
[K1] Kimodo로 발차기 동작 만들기 (GPU PC에서 실행, 설치는 docs/kimodo_setup.md)

무엇을 만드나 (최종 test 실패 분석에서 부족했던 것 위주)
  - 돌려차기: 학습 영상은 대부분 오른발·느린 튜토리얼 → 왼발, 빠른 연속 발차기를 일부러 포함
  - 앞차기·회오리도 같은 수로 만들어서 클래스 균형을 맞춘다 (한 클래스만 늘리면 그 클래스 쪽으로 예측이 쏠릴 수 있음)
  프롬프트는 Kimodo 권장대로 "A person ..."으로 시작하고, 한 문장에 동작 하나만 쓴다.

결과: ../data/kimodo_raw/<클래스>/<프롬프트번호>_<샘플>.npz
      posed_joints (T, 77, 3) [m], fps, prompt 만 남겨서 작게 저장 (클립 하나 약 0.5MB)
      이 폴더를 git에 올리면 클라우드에서 k2_kimodo_to_mediapipe.py로 변환한다.

사용 (8GB GPU면 텍스트 인코더를 CPU로):
  TEXT_ENCODER_DEVICE=cpu python k1_generate_kimodo.py --samples 5 --duration 4
  먼저 한두 개만 확인: python k1_generate_kimodo.py --samples 1 --only roundhouse_kick
"""
import argparse
import json
from pathlib import Path

import numpy as np

PROMPTS = {
    "front_kick": [
        "A person does a martial arts front kick with the right leg, lifting the knee and snapping the foot forward.",
        "A person does a martial arts front kick with the left leg, lifting the knee and snapping the foot forward.",
        "A person in a fighting stance quickly does two front kicks with the right leg.",
        "A person does a slow front kick with the right leg and returns to a fighting stance.",
    ],
    "roundhouse_kick": [
        "A person does a roundhouse kick with the right leg, turning the hips and swinging the leg sideways.",
        "A person does a roundhouse kick with the left leg, turning the hips and swinging the leg sideways.",
        "A person in a fighting stance quickly does two roundhouse kicks with the left leg.",
        "A person does a fast high roundhouse kick with the right leg and steps back into a fighting stance.",
    ],
    "tornado_kick": [
        "A person spins around, jumps and does a spinning roundhouse kick in the air, then lands.",
        "A person does a jumping spinning kick, turning a full circle in the air before kicking.",
        "A person does a tornado kick: steps, spins, jumps and kicks with the other leg while airborne.",
        "A person does a 360 degree jumping roundhouse kick and lands in a fighting stance.",
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5, help="프롬프트마다 만들 개수")
    ap.add_argument("--duration", type=float, default=4.0, help="초 (Kimodo 최대 10초)")
    ap.add_argument("--steps", type=int, default=100, help="디퓨전 단계 수")
    ap.add_argument("--only", default=None, help="이 클래스만")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "kimodo_raw"))
    a = ap.parse_args()

    import torch
    from kimodo import DEFAULT_MODEL, load_model
    from kimodo.tools import seed_everything

    device = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)
    model = load_model(DEFAULT_MODEL, device=device, default_family="Kimodo")
    fps = float(model.fps)
    out = Path(a.out)
    log = []
    for ci, (cls, prompts) in enumerate(PROMPTS.items()):
        if a.only and cls != a.only:
            continue
        (out / cls).mkdir(parents=True, exist_ok=True)
        for pi, prompt in enumerate(prompts):
            seed_everything(a.seed + 100 * ci + pi)   # 클래스·프롬프트마다 고정된 시드 (재현 가능)
            res = model(prompt, int(a.duration * fps), num_denoising_steps=a.steps, num_samples=a.samples,
                        post_processing=True, return_numpy=True)
            P = np.asarray(res["posed_joints"])
            if P.ndim == 3:
                P = P[None]
            for si in range(len(P)):
                path = out / cls / f"p{pi}_s{si:02d}.npz"
                np.savez_compressed(path, posed_joints=P[si].astype(np.float32), fps=np.float32(fps), prompt=prompt)
                log.append(dict(cls=cls, file=str(path.name), prompt=prompt, frames=int(P[si].shape[0])))
            print(f"[ok] {cls} p{pi}: {len(P)}개  '{prompt[:60]}...'")
    json.dump(log, open(out / f"log_{a.only or 'all'}.json", "w"), indent=1, ensure_ascii=False)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
