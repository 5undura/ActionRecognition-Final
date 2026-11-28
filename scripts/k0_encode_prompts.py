"""
[K0] 프롬프트를 미리 숫자 벡터로 바꿔 저장 (Llama-3-8B가 필요한 단계, 한 번만)

왜 따로 하나
  Kimodo는 문장을 Llama-3-8B 기반 텍스트 인코더(LLM2Vec)로 벡터 하나(4096차원)로 바꾼 뒤 그걸 보고 동작을 만든다.
  이 인코더가 메모리 약 16GB를 차지해서, 메모리 16GB PC나 8GB GPU에서는 Kimodo 본체와 같이 올리기 어렵다.
  이 프로젝트는 문장 12개만 쓰므로, 인코더를 한 번만 띄워 12개를 미리 벡터로 바꿔 두면
  동작 생성(k1)에서는 인코더 없이 Kimodo 본체(GPU 3GB 이하)만 쓰면 된다.

필요: Hugging Face에서 meta-llama/Meta-Llama-3-8B-Instruct 접근 승인 + hf auth login
메모리: CPU에서 bf16으로 약 16GB. RAM 16GB PC는 WSL 스왑(가상 메모리)을 늘려서 돌린다 (docs/kimodo_setup.md). 느리지만 한 번이면 된다.

결과: ../data/kimodo_raw/text_emb.npz  (prompts: 문장 목록, emb: (N, 4096))
사용: TEXT_ENCODER_DEVICE=cpu python k0_encode_prompts.py
"""
import os
from pathlib import Path

import numpy as np

import sys

from k1_generate_kimodo import PROMPTS, PROMPTS_EXTRA

EXTRA = "--extra" in sys.argv   # K4 문장 → text_emb_extra.npz
OUT = Path(__file__).resolve().parent.parent / "data" / "kimodo_raw" / ("text_emb_extra.npz" if EXTRA else "text_emb.npz")


def main():
    os.environ.setdefault("TEXT_ENCODER_DEVICE", "cpu")
    from kimodo.model.load_model import _build_local_text_encoder_conf
    from kimodo.model.loading import instantiate_from_dict

    enc = instantiate_from_dict(_build_local_text_encoder_conf())
    prompts = [p for ps in (PROMPTS_EXTRA if EXTRA else PROMPTS).values() for p in ps]
    embs = []
    for i, p in enumerate(prompts):
        feat, _ = enc([p])                       # (1, 1, 4096): 문장 하나 = 벡터 하나
        embs.append(feat[0, 0].float().cpu().numpy())
        print(f"[{i + 1}/{len(prompts)}] {p[:70]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, prompts=np.array(prompts), emb=np.stack(embs).astype(np.float32))
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
