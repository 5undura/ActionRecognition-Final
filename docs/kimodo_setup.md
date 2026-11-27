# Kimodo로 발차기 동작 만들기 (합성 데이터 실험 K)

## 왜 하나
최종 test에서 돌려차기 3개가 모두 회오리로 틀렸다. 학습 돌려차기 영상은 대부분 오른발로 천천히 차는 튜토리얼이고, test 돌려차기는 왼발이거나 훨씬 빠른 시범이었다. 학습 방법을 8가지 바꿔도(T 실험) 결과가 안 움직여서 병목은 데이터라고 판단했다. 직접 촬영은 하지 않기로 했으므로, 부족한 종류의 동작을 동작 생성 모델로 만들어 학습에 더해 본다.

Kimodo(NVIDIA, 2026)는 700시간 분량의 광학 모션캡처로 학습한 동작 생성 모델이다. "A person does a roundhouse kick with the left leg"처럼 글로 쓰면 3D 관절 동작을 만든다. 코드는 Apache-2.0, 가중치는 NVIDIA Open Model License로 공개돼 있다 (github.com/nv-tlabs/kimodo).

## 전체 흐름
| 단계 | 어디서 | 스크립트 |
|---|---|---|
| 1. 동작 생성 (GPU 필요) | 3060 Ti PC | `scripts/k1_generate_kimodo.py` → `data/kimodo_raw/<클래스>/*.npz` |
| 2. MediaPipe 33관절 형식으로 변환 + 확인 그림 | 클라우드 (CPU) | `scripts/k2_kimodo_to_mediapipe.py` → `data/synth_keypoints/` |
| 3. 합성 동작을 학습에 더해 교차검증 | 클라우드 | `s6_cv.py --synth synth_keypoints` |
| 4. 효과가 있으면 최종 모델 다시 학습 | 클라우드 | `s7_final.py --synth synth_keypoints` |

## 필요한 것
- Hugging Face 계정과 두 가지 접근 권한
  1. `meta-llama/Meta-Llama-3-8B-Instruct`: Kimodo가 글을 숫자로 바꿀 때 쓰는 모델. 모델 페이지에서 이름·소속을 적고 접근 신청 (Meta가 승인, 보통 몇 분~몇 시간)
  2. 읽기 토큰: huggingface.co/settings/tokens 에서 Read 토큰 생성
- GPU: Kimodo 본체는 3GB 이하로 돈다. 다만 텍스트 인코더(Llama 8B)를 GPU에 올리면 약 17GB가 필요해서 3060 Ti(8GB)로는 안 된다. `TEXT_ENCODER_DEVICE=cpu`로 텍스트 인코더만 CPU에서 돌린다. 이때 PC 메모리(RAM)가 약 16GB 이상 비어 있어야 한다.
- Kimodo는 Linux에서 개발·테스트됐다. Windows에서는 WSL2(Windows 안의 Ubuntu)로 돌리는 게 안전하다.

## 3060 Ti PC 설치 (WSL2)
PowerShell(관리자)에서 한 번:
```
wsl --install -d Ubuntu-22.04
```
재부팅 후 Ubuntu 창에서:
```
nvidia-smi
```
GPU 이름이 나오면 Windows 드라이버가 WSL에서도 잡힌 것이다 (WSL 안에 드라이버를 따로 설치하지 않는다).

WSL이 쓸 수 있는 메모리를 늘려 둔다. Windows의 `C:\Users\<이름>\.wslconfig` 파일에:
```
[wsl2]
memory=24GB
```
(PC 메모리가 32GB일 때. 16GB PC면 이 방법은 어렵다 → 아래 '메모리가 부족하면')

Ubuntu 창에서:
```
sudo apt update
sudo apt install -y python3.10-venv git
python3 -m venv ~/kimodo-env
source ~/kimodo-env/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install git+https://github.com/nv-tlabs/kimodo.git
pip install --upgrade huggingface_hub
hf auth login
```
마지막 줄에서 읽기 토큰을 붙여 넣는다.

## 생성
비공개 저장소라 clone할 때 GitHub 로그인이 필요하다 (맥북에서 쓴 것과 같은 토큰).
```
git clone https://github.com/5undura/ActionRecognition-Final.git
cd ActionRecognition-Final/scripts
TEXT_ENCODER_DEVICE=cpu python k1_generate_kimodo.py --only roundhouse_kick --samples 1
```
처음 실행할 때 Kimodo 가중치와 Llama 모델(약 16GB)을 내려받는다. 이 한 번이 잘 되면 전부 만든다:
```
TEXT_ENCODER_DEVICE=cpu python k1_generate_kimodo.py --samples 5
cd ..
git add -f data/kimodo_raw
git commit -m "Kimodo generated kicks"
git pull --rebase
git push
```
3클래스 × 프롬프트 4개 × 5개 = 60개 동작 (각 4초). `data/kimodo_raw`는 관절 좌표만 들어 있어 수십 MB 정도다.

## 메모리가 부족하면
- 맥북 메모리가 16GB 이상이면 맥북에서 같은 명령을 돌려 볼 수 있다 (`device`가 mps로 잡힘). Kimodo는 맥에서 테스트되지 않아서 안 될 수도 있다.
- 텍스트 인코딩은 프롬프트 12개만 하면 되므로, 안 되면 프롬프트 수를 줄이거나 다른 방법을 찾는다.

## 변환과 확인 (클라우드에서 할 일)
```
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise
```
- 좌표 맞추기: Kimodo는 y 위, 사람이 +z를 봄, 왼쪽이 +x. 우리 데이터(MediaPipe world, y를 뒤집어 저장)는 y 위, 카메라 쪽이 −z, 카메라를 보는 사람의 왼쪽이 +x. 그래서 (X, Y, −Z)로 바꾸고 엉덩이 중심을 원점으로 옮긴다. SOMA 표준 T자세로 확인함: 왼쪽 어깨 x=+0.17, 코 z=−0.12(카메라 쪽), 발목 y=−0.85 (실제 데이터는 −0.73~−0.79).
- 카메라 방향 다양화: 몸을 0°, ±30° 돌린 버전을 같이 만든다.
- MediaPipe 흉내: 관절마다 천천히 변하는 오차(약 1.5cm, 깊이는 3배)를 더한다. 깨끗한 모션캡처를 그대로 쓰면 실제 입력과 달라서 모델이 '깨끗하면 합성'이라는 지름길을 배울 수 있다.
- `data/synth_keypoints/preview/`의 그림으로 발차기 모양이 맞는지 눈으로 본다. 특히 회오리 발차기는 Kimodo 학습 데이터에 거의 없을 수 있다 (BONES-SEED의 무술 동작은 20개뿐). 모양이 이상한 클래스는 빼고 실험한다.

## 실험 계획 (한 번에 하나씩, 겹 배정 3 × 시드 3)
| 실험 | 바꾼 것 | 확인할 것 |
|---|---|---|
| K0 | 기준: 1D-CNN + 원본 (0.447) | |
| K1 | + 합성 동작 (세 클래스 모두) | 발차기 BA, 특히 돌려차기 재현율 (지금 0.34) |
| K2 | + 합성 돌려차기만 | 효과가 돌려차기 보강 때문인지 |
| K3 | K1에서 노이즈 없이 | MediaPipe 흉내가 필요한지 |
- 합성 동작은 모든 겹의 학습에만 들어가고, 평가는 지금처럼 실제 영상만으로 한다.
- test 8영상은 이미 한 번 봤으므로, K 실험은 교차검증으로 판단하고 test는 '사후 확인'으로만 따로 적는다.
