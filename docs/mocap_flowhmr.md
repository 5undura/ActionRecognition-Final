# 경쟁 모델 FlowHMR 측정 (설치 단계에서 멈춤)

이 문서에만 기록한다. 보고서와 다른 기록 문서는 건드리지 않는다.

## 왜 하려 했는가
경쟁 프로그램 RGB MoCap이 자체 비교에서 품질이 가장 좋다고 한 모델이 FlowHMR(https://github.com/flowhmr/flowhmr, 논문 arXiv 2610.03691)이다. 우리 AIST++ 기준(실험 C·H의 30시퀀스)으로는 숫자를 낸 적이 없어서, GVHMR(MPJPE 85.1mm), GEM-X(62.6mm), MediaPipe(126.0mm)와 같은 조건으로 재 보려고 했다.

## 결과: 사용자 계정이 필요한 두 파일 때문에 멈췄다 (2026-12-04)
설치 제한은 3시간이었고, 시작(19:36)부터 약 25분 만에 소프트웨어 설치는 끝났지만 사용자가 직접 받아야 하는 파일 두 가지가 없어서 실행하지 못했다. 시간을 더 써도 풀리지 않는 문제라 여기서 멈췄다. 그래서 계획 단계(colab/flowhmr_batch.py, s34 스크립트, s17 수정)는 시작하지 않았고 측정 숫자는 없다.

### 막힌 지점
FlowHMR에 들어 있는 시험 실행(`run_v2m_demo_generation.py assets/example/example.mp4`)이 다음 파일이 없다고 하고 멈췄다.
- `ckpts/sam-3d-body-dinov3/model.ckpt`, `ckpts/sam-3d-body-dinov3/assets/mhr_model.pt`: Meta의 SAM 3D Body 가중치. Hugging Face 저장소 `facebook/sam-3d-body-dinov3`이 수동 승인(gated manual)이라 Hugging Face 계정으로 접근을 신청하고 승인받은 뒤 로그인해야 받을 수 있다. 이 컴퓨터에는 Hugging Face 로그인 토큰이 없고, 받으려 하자 401(GatedRepoError)이 났다. FlowHMR은 이것을 몸 특징 추출기로 쓰므로 빼고 돌릴 수 없다.
- `assets/body_models/smplh/neutral/model.npz`: SMPL-H 중립 몸 모델(AMASS의 smplh_amass_neutral). MANO 사이트(https://mano.is.tue.mpg.de/)에 가입하고 라이선스에 동의해야 받는다. 드라이브 MoCap 폴더에는 SMPL과 SMPL-X만 있고 SMPL-H는 없었다.

### 된 것
- 저장소: `C:\3DMoCap\FlowHMR` (커밋 269e76c), 서브모듈 `third_party/sam-3d-body` (b5c765a, 코드만).
- 환경: `C:\3DMoCap\flowhmr_env` (Python 3.10.11). 공식은 torch 2.5.1 cu118인데 RTX 5090(Blackwell)은 cu118로 돌지 않아서 torch 2.7.1+cu128, torchvision 0.22.1을 넣었다. `requirements.txt`에서 torch 고정 줄만 빼고 나머지와 `tools/web/requirements.txt`를 그대로 설치했고 충돌은 없었다. `torch.cuda.is_available()`가 True, 장치 이름 NVIDIA GeForce RTX 5090, GPU 행렬 곱이 돌았다.
- 받은 가중치(승인이 필요 없는 것): YOLO26m(`ckpts/yolo26m/yolo26m.pt`, 44MB), Pi4 카메라(`ckpts/pi4/model.safetensors`, 2.0GB), FlowHMR `flowhmr_latest`(`checkpoints/flowhmr_latest/flowhmr_latest.ckpt`, 1.8GB), 관절 회귀 행렬 `smpl_neutral_J_regressor.pt`(GVHMR 저장소의 공개 파일). Pi4 카메라 코드는 `tools/setup_pi4_camera.py`로 `third_party/pi4_camera`에 설치했다. 가중치는 저장소에 올리지 않았다.

### 시도한 명령 (요약)
```
git clone https://github.com/flowhmr/flowhmr FlowHMR
git submodule update --init --recursive -- third_party/sam-3d-body
py -3.10 -m venv flowhmr_env
# 새 환경의 pip(23)가 SSL 인증서를 확인하지 못해(truststore 없음) 처음 설치가 모두 실패했다.
# 그래서 GEM-X 환경의 pip 26.3(truststore 내장)을 --python 옵션으로 새 환경에 썼다.
gemx_env/python -m pip --python flowhmr_env/python install --upgrade pip truststore
gemx_env/python -m pip --python flowhmr_env/python install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
gemx_env/python -m pip --python flowhmr_env/python install -r requirements.txt(torch 줄 뺌) -r tools/web/requirements.txt
hf_hub_download: Ultralytics/YOLO26 yolo26m.pt, yyfz233/Pi4 model.safetensors, fafsaf1/flowhmr-0.46B flowhmr_latest/*
python tools/setup_pi4_camera.py
hf_hub_download: facebook/sam-3d-body-dinov3 → 401 GatedRepoError (막힘)
python run_v2m_demo_generation.py assets/example/example.mp4 → missing files 세 개 (위)
```

### 라이선스
- 코드: Apache-2.0 (저장소 LICENSE).
- FlowHMR 가중치: 학술용, 비상업 교육·연구·비영리 목적만 허용하고 개인 상업 라이선스는 없다고 적혀 있다. FlowHMR로 만든 동작 결과물은 상업적으로도 써도 되지만, 가중치와 제3자 구성요소(SAM 3D Body, SMPL-H, YOLO26 등)는 각자의 라이선스를 따른다고 한다. 우리 수업 과제는 비상업 교육 목적이라 가중치 조건에는 맞는다.
- SAM 3D Body는 Meta의 별도 라이선스(승인 필요), SMPL-H는 MANO 라이선스(가입 필요)다.

### 다시 하려면
1. Hugging Face에서 `facebook/sam-3d-body-dinov3` 접근을 신청해 승인받고, 이 컴퓨터에서 `hf auth login`(또는 `huggingface-cli login`)을 한다.
2. MANO 사이트에서 SMPL-H(AMASS용 smplh_amass_neutral)를 받아 `assets/body_models/smplh/neutral/model.npz`에 둔다.
3. 그 뒤 시험 실행이 통과하면, 원래 계획(기존 AIST++ 30시퀀스, 30fps로 다시 쓴 영상, 고정 카메라, s17 지표와 s22 Ga2 높이 복원, 처리 시간과 피크 VRAM)을 이 문서에 먼저 적고 실행한다. 환경과 받은 가중치는 지우지 않고 남겨 두었다.
