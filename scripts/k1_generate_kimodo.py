"""
[K1] Kimodo로 발차기 동작 만들기 (설치는 docs/kimodo_setup.md)

K1의 60개와 K4의 추가 60개(--extra)는 모두 CPU로 만들었다 (60개에 약 2시간). GPU가 있으면 자동으로 GPU를 쓴다.

무엇을 만드나 (최종 test 실패 분석에서 부족했던 것 위주)
  - 돌려차기: 학습 영상은 대부분 오른발·느린 튜토리얼 → 왼발, 빠른 연속 발차기를 일부러 포함
  - 앞차기·돌개차기도 같은 수로 만들어서 클래스 균형을 맞춘다 (한 클래스만 늘리면 그 클래스 쪽으로 예측이 쏠릴 수 있음)
  프롬프트는 Kimodo 권장대로 "A person ..."으로 시작하고, 한 문장에 동작 하나만 쓴다.

결과: ../data/kimodo_raw/<클래스>/<프롬프트번호>_<샘플>.npz
      posed_joints (T, 77, 3) [m], fps, prompt 만 남겨서 작게 저장 (클립 하나 약 0.5MB)
      이 폴더를 k2_kimodo_to_mediapipe.py로 변환해서 학습에 쓴다.

사용:
  1) k0_encode_prompts.py로 문장 벡터를 먼저 만들어 둔다 (../data/kimodo_raw/text_emb.npz)
  2) python k1_generate_kimodo.py --samples 1 --only roundhouse_kick     (먼저 하나만 확인)
     python k1_generate_kimodo.py --samples 5
  text_emb.npz가 있으면 Llama 없이 그 벡터를 쓴다 (GPU 메모리 3GB 이하, RAM도 적게 씀).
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


# K4: 실제 발차기에 더 가깝게 (실제는 대부분 발목이 엉덩이보다 낮음) + 왼발·크게 도는 돌려차기
PROMPTS_EXTRA = {
    "front_kick": [
        "A person does a low front kick to waist height with the right leg and pulls the foot back quickly.",
        "A person does a low front kick to waist height with the left leg and pulls the foot back quickly.",
        "A person steps forward and does a front push kick to the stomach with the right leg.",
        "A person in a fighting stance does a quick front snap kick at knee height with the front leg.",
    ],
    "roundhouse_kick": [
        "A person does a roundhouse kick to the body at waist height with the right leg, pivoting on the standing foot.",
        "A person does a roundhouse kick to the body at waist height with the left leg, pivoting on the standing foot.",
        "A person turns the hips fully and does a fast roundhouse kick with the left leg, then returns to stance.",
        "A person does a low roundhouse kick to the thigh with the rear leg and steps back.",
    ],
    "tornado_kick": [
        "A person spins on one foot, jumps and does a spinning hook kick in the air with the left leg.",
        "A person takes a step, turns around quickly and does a jumping spinning roundhouse kick with the right leg.",
        "A person does a fast tornado kick, spinning a full turn and kicking at head height, then lands balanced.",
        "A person does a jumping 360 spin kick from a fighting stance and lands facing forward.",
    ],
}


class CachedTextEncoder:
    """Kimodo의 텍스트 인코더 자리에 끼우는 대용품: 미리 저장한 문장 벡터를 돌려준다.
    Kimodo 인코더와 같은 모양으로 반환: (문장 수, 1, 4096) 텐서와 길이 목록 [1, 1, ...]. 빈 문장('')은 0 벡터."""

    def __init__(self, path):
        import torch
        z = np.load(path)
        self.table = {str(p): torch.from_numpy(e) for p, e in zip(z["prompts"], z["emb"])}
        self.dim = z["emb"].shape[1]
        self.device = "cpu"

    def to(self, device=None, dtype=None):
        if device is not None:
            self.device = device
        return self

    def eval(self):
        return self

    def __call__(self, texts):
        import torch
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for t in texts:
            if not t.strip():
                rows.append(torch.zeros(self.dim))
            elif t in self.table:
                rows.append(self.table[t])
            else:
                raise KeyError(f"미리 만든 벡터에 없는 문장: {t!r} → k0_encode_prompts.py를 다시 실행")
        return torch.stack(rows)[:, None].to(self.device), [1] * len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5, help="프롬프트마다 만들 개수")
    ap.add_argument("--duration", type=float, default=4.0, help="초 (Kimodo 최대 10초)")
    ap.add_argument("--steps", type=int, default=100, help="디퓨전 단계 수")
    ap.add_argument("--only", default=None, help="이 클래스만")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "kimodo_raw"))
    ap.add_argument("--emb", default=None, help="문장 벡터 파일 (기본: <out>/text_emb.npz)")
    ap.add_argument("--extra", action="store_true", help="K4: PROMPTS_EXTRA 문장으로 만들기 (파일 이름 q0~q3)")
    a = ap.parse_args()

    import torch
    from kimodo import DEFAULT_MODEL, load_model
    from kimodo.tools import seed_everything

    device = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)
    emb_path = Path(a.emb) if a.emb else Path(a.out) / "text_emb.npz"
    text_encoder = CachedTextEncoder(emb_path).to(device) if emb_path.exists() else None
    print("text encoder:", "미리 만든 벡터 " + str(emb_path) if text_encoder else "Llama (메모리 많이 씀)")
    model = load_model(DEFAULT_MODEL, device=device, default_family="Kimodo", text_encoder=text_encoder)
    fps = float(model.fps)
    out = Path(a.out)
    log = []
    table = PROMPTS_EXTRA if a.extra else PROMPTS
    stem = "q" if a.extra else "p"
    for ci, (cls, prompts) in enumerate(table.items()):
        if a.only and cls != a.only:
            continue
        (out / cls).mkdir(parents=True, exist_ok=True)
        for pi, prompt in enumerate(prompts):
            seed_everything(a.seed + 100 * ci + pi + (1000 if a.extra else 0))   # 클래스·프롬프트마다 고정된 시드 (재현 가능)
            res = model(prompt, int(a.duration * fps), num_denoising_steps=a.steps, num_samples=a.samples,
                        post_processing=True, return_numpy=True)
            P = np.asarray(res["posed_joints"])
            if P.ndim == 3:
                P = P[None]
            for si in range(len(P)):
                path = out / cls / f"{stem}{pi}_s{si:02d}.npz"
                np.savez_compressed(path, posed_joints=P[si].astype(np.float32), fps=np.float32(fps), prompt=prompt)
                log.append(dict(cls=cls, file=str(path.name), prompt=prompt, frames=int(P[si].shape[0])))
            print(f"[ok] {cls} p{pi}: {len(P)}개  '{prompt[:60]}...'")
    json.dump(log, open(out / f"log_{a.only or 'all'}.json", "w"), indent=1, ensure_ascii=False)
    print(f"→ {out}")


if __name__ == "__main__":
    main()
