# Kimodo로 발차기 동작 만들기 (합성 데이터 실험 K)

## 왜 하나
최종 test에서 돌려차기 3개가 모두 돌개차기로 틀렸다. 학습 돌려차기 영상은 대부분 오른발로 천천히 차는 튜토리얼이고, test 돌려차기는 왼발이거나 훨씬 빠른 시범이었다. 학습 방법을 8가지 바꿔도(T 실험) 결과가 안 움직여서 병목은 데이터라고 판단했다. 직접 촬영은 하지 않기로 했으므로, 부족한 종류의 동작을 동작 생성 모델로 만들어 학습에 더해 본다.

Kimodo(NVIDIA, 2026)는 700시간 분량의 광학 모션캡처로 학습한 동작 생성 모델이다. "A person does a roundhouse kick with the left leg"처럼 글로 쓰면 3D 관절 동작을 만든다. 코드는 Apache-2.0, 가중치는 NVIDIA Open Model License로 공개돼 있다 (github.com/nv-tlabs/kimodo).

## 전체 흐름
| 단계 | 스크립트 | 결과 |
|---|---|---|
| 1. 문장을 벡터로 바꾸기 (한 번만) | `scripts/k0_encode_prompts.py` | `data/kimodo_raw/text_emb.npz` |
| 2. 동작 생성 | `scripts/k1_generate_kimodo.py` | `data/kimodo_raw/<클래스>/*.npz` (SOMA 77관절) |
| 3. MediaPipe 33관절 형식으로 변환, 확인 그림 | `scripts/k2_kimodo_to_mediapipe.py` | `data/synth_keypoints/` |
| 4. 합성 동작을 학습에 더해 교차검증 | `s6_cv.py --synth synth_keypoints` | `results/cv/K1_synth_all.json` |
| 5. 최종 모델 학습 | `s7_final.py --synth synth_keypoints` | `results/final/final_cnn_raw_kimodo/` |

1·2단계의 결과(`data/kimodo_raw`)는 저장소에 올려 두었으므로, 재현할 때는 3단계부터 하면 된다.

## 실제로 돌린 환경
- 문장 벡터와 동작 생성 모두 GPU 없이 CPU에서 돌렸다. 문장 벡터는 Llama-3-8B 기반 인코더(LLM2Vec)를 bf16으로 올려 12문장을 한 번만 바꿨고, 동작 생성은 그 벡터를 읽어서 인코더 없이 돌렸다. 60개에 약 2시간 걸렸다. K4에 쓴 추가 60개(`data/kimodo_raw_extra`)도 같은 방법으로 CPU에서 만들었다.
- 이렇게 나눈 이유: Kimodo 본체는 메모리 3GB 이하로 돌지만 텍스트 인코더가 약 16GB를 쓴다. 문장이 12개뿐이라 인코더를 한 번만 띄워 벡터를 저장해 두면(`k0`), 생성(`k1`)에서는 인코더가 필요 없다.
- GPU가 있으면 `k1_generate_kimodo.py`가 자동으로 GPU를 쓴다. 코랩 T4에서 돌릴 수 있게 노트북(`colab/kimodo_generate.ipynb`, `scripts/k1_make_colab.py`로 생성)도 만들어 두었다. 보고서에 쓴 동작(K1의 60개, K4의 추가 60개)은 모두 CPU로 만든 것이다.

## 설치와 실행
Kimodo는 Linux에서 개발됐다. Python 3.10 가상환경에서:
```
pip install torch
pip install git+https://github.com/nv-tlabs/kimodo.git
pip install --upgrade huggingface_hub
```
문장 벡터를 새로 만들 때만 Llama 모델이 필요하다. Hugging Face에서 meta-llama/Meta-Llama-3-8B-Instruct 접근 승인을 받고 `hf auth login`으로 로그인한다. 저장소의 `text_emb.npz`를 그대로 쓰면 이 단계는 필요 없다.
```
cd scripts
TEXT_ENCODER_DEVICE=cpu python k0_encode_prompts.py                 # 문장 12개 → data/kimodo_raw/text_emb.npz
python k1_generate_kimodo.py --only roundhouse_kick --samples 1     # 하나만 만들어 확인
python k1_generate_kimodo.py --samples 5                            # 3클래스 × 문장 4개 × 5개 = 60개 (각 4초)
```
`text encoder: 미리 만든 벡터 ...`라고 나오면 Llama 없이 도는 것이다.

## 변환과 확인
```
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise
```
- 좌표 맞추기: Kimodo는 y 위, 사람이 +z를 봄, 왼쪽이 +x. 내 데이터(MediaPipe world, y를 뒤집어 저장)는 y 위, 카메라 쪽이 −z, 카메라를 보는 사람의 왼쪽이 +x. 그래서 (X, Y, −Z)로 바꾸고 엉덩이 중심을 원점으로 옮긴다. SOMA 표준 T자세로 확인함: 왼쪽 어깨 x=+0.17, 코 z=−0.12(카메라 쪽), 발목 y=−0.85 (실제 데이터는 −0.73~−0.79).
- 카메라 방향 다양화: 몸을 0°, ±30° 돌린 버전을 같이 만든다.
- MediaPipe 흉내: 관절마다 천천히 변하는 오차(약 1.5cm, 깊이는 3배)를 더한다. 깨끗한 모션캡처를 그대로 쓰면 실제 입력과 달라서 모델이 깨끗한 동작을 합성으로 구분하는 지름길을 배울 수 있다.
- `data/synth_keypoints/preview/`의 그림으로 발차기 모양이 맞는지 눈으로 봤다. 돌려차기와 돌개차기는 모양이 분명했고, 앞차기는 차는 순간이 짧고 팔 움직임이 어색한 것이 있었다.

## 실험 (한 번에 하나씩, 겹 배정 3 × 시드 3)
| 실험 | 바꾼 것 | 발차기 BA | 결정 |
|---|---|---|---|
| 기준 | 1D-CNN + 원본 | 0.447 ± 0.026 | |
| K1 | + 합성 동작 (세 클래스 모두) | 0.504 ± 0.034 | 채택 |
| K2 | + 합성 돌려차기만 | 0.425 ± 0.023 | 미채택 |
| K3 | K1에서 노이즈 없이 | 0.484 ± 0.036 | 미채택 |
| K4 | 문장 2배 + 각도 ±60° | 0.469 ± 0.025 | 미채택 |
- 합성 동작은 모든 겹의 학습에만 들어가고, 평가는 실제 영상만으로 한다.
- test 8영상은 K 실험 전에 이미 봤으므로, K 실험은 교차검증으로 판단하고 test는 사후 확인으로만 따로 적었다.
- K3과 K4에 쓴 변환:
```
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints_clean --yaw 0 30 -30
python k1_generate_kimodo.py --samples 5 --extra --out ../data/kimodo_raw_extra --emb ../data/kimodo_raw/text_emb_extra.npz
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints_k4 --yaw 0 30 -30 60 -60 --noise
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw_extra --dst ../data/synth_keypoints_k4 --yaw 0 30 -30 60 -60 --noise --seed 1
```
자세한 숫자와 해석은 `docs/experiment_log.md`의 K, K4 절.
