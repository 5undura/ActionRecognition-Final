# GEM-X: 두 번째 몸 모델 추정기로 캡처 정확도 다시 재기

이 문서에만 기록한다. 보고서(`report_draft.md`), 실험 기록(`experiment_log.md`), `mocap_extension.md`는 다른 컴퓨터에서 고치고 있어서 건드리지 않는다. 분류기와 최종 모델은 이 실험과 관계없고 바꾸지 않는다.

## 계획 (실행 전에 적음, 2026-12-04)

### 왜 하는가
실험 C·H에서 AIST++ 30시퀀스(정면 카메라 c01)로 잰 몸 12관절 위치 오차(MPJPE, 카메라 기준, 엉덩이 중심)는 MediaPipe 원본이 126.0mm, GVHMR이 85.1mm였다. 실험 G에서는 GVHMR 결과에 내 높이 복원(화면 좌표의 발 닿음으로 골반 높이를 다시 구함)을 붙이면 골반 높이가 좋아지는지 봤다. 지금까지 몸 모델 기반 추정기는 GVHMR 하나뿐이라, "몸 모델을 쓰면 좋아진다"와 "높이 복원이 통한다"가 GVHMR에만 해당하는 이야기인지 알 수 없다. NVIDIA가 2026년에 공개한 GEM-X(SOMA 77관절 몸 모델, 영상 전체를 보는 Body Motion 모델)를 같은 데이터·같은 지표로 재서 두 번째 추정기로 확인한다.

### 설치
- 코드: https://github.com/NVlabs/GEM-X (커밋 4aef145), 별도 폴더 `C:\3DMoCap\GEM-X`, 별도 가상환경. 요구 사항은 Python 3.10 이상, torch 2.10 이상(2.x)이다. RTX 5090이라 CUDA 12.8용 torch(cu128)를 먼저 깔고 `pip install -e .[video]`로 설치한다.
- 먼저 네이티브 Windows로 해 보고, 안 되면 WSL2, 그다음 저장소의 Dockerfile 순서로 한다. 설치를 시작한 시각은 14:48이고, 17:48까지 영상 하나를 돌리지 못하면 멈추고 막힌 지점을 이 문서에 적는다.
- 가중치: Hugging Face `nvidia/GEM-X`에서 Body Pose(`body_s240000.ckpt`), Body Motion native77(`motion_native77_e774_s292175.ckpt`, `motion_stats_raw.npz`), 2D 관절 모델(`vitpose.pth`), 설정 파일만 받는다. 손 모델(EgoHand)은 받지 않는다. 사람 검출기는 문서에 적힌 OpenMMLab YOLOX-X HumanArt ONNX를 받는다.
- Motion 출력은 SOMA 몸 모델의 회전·이동 값이라 관절 위치를 얻으려면 SOMA-X 자산(`nvidia/SOMA-X` v0.3.3의 `SOMA_neutral.npz`, `SOMA_template_rig.usda`, `SOMA_procedural_transforms.json`)이 필요하다. 메시 보정(correctives)은 관절 위치에 필요 없어서 받지 않는다.
- 라이선스: 코드 Apache-2.0, 가중치 NVIDIA Open Model License. SOMA-X 자산의 라이선스도 받을 때 확인해서 적는다. 가중치와 자산은 저장소에 올리지 않는다.

### 데이터
- 실험 C·H와 같은 AIST++ 30시퀀스(`data/aist_gt/subset.txt`), 정면 카메라 c01. 영상은 `s16_gt_fetch_aist.py`의 내려받기 함수와 주소로 받는다(주석 zip은 이미 정리된 `data/aist_gt`가 있어서 다시 받지 않는다). 영상은 커밋하지 않고 끝나면 지운다.
- 60fps 영상을 `colab/gvhmr_batch.py`의 `rewrite_video`와 같은 방법(OpenCV로 읽고 두 프레임마다 하나, libx264 crf 17, 30fps)으로 다시 쓴다. 그래서 프레임 번호가 `data/aist_keypoints/fps30`(MediaPipe)과 `data/aist_keypoints_gvhmr/fps30`(GVHMR)과 1:1로 맞는다. GEM-X의 `motion-video`는 입력을 다시 30fps로 맞추는데, 이미 30fps라 프레임 수가 그대로인지 영상마다 확인한다.
- 카메라는 고정 설정(`--camera-mode static`)으로 돌린다. GVHMR도 고정 카메라 설정(`-s`)이었다. 초점거리는 둘 다 기본값(GVHMR은 화면 대각선 길이, GEM-X는 대각선 기반 추정)을 쓴다.

### 만드는 것
- `colab/gemx_batch.py`: 영상마다 npz 하나를 `data/gemx_out/aist/`에 저장한다. 내용은 joints_incam (T,77,3), joints_global (T,77,3), joint_names, K, src_frames, src_fps, seconds와 SOMA 관절 회전·루트 이동(incam/global). GVHMR npz(`data/gvhmr_out/aist`)와 같은 이름을 써서 s22가 그대로 읽게 한다. 영상마다 처리 시간과 피크 VRAM(`torch.cuda.max_memory_allocated`)을 같이 저장한다.
- `scripts/s28_gemx_to_mediapipe.py`: SOMA 77관절 → MediaPipe 33관절은 `k2_kimodo_to_mediapipe.py`의 대응표(`soma_to_mp33`)를 그대로 쓰고, s18과 같은 npz 형식으로 `data/aist_keypoints_gemx/fps30`에 저장한다. 좌표축 방향은 s18과 같게 맞추고, 화면 투영이 MediaPipe 화면 좌표와 겹치는지로 확인한다.
- `scripts/s17_gt_eval.py`: `--hmr gemx`가 되도록 최소한만 고친다. 지금은 `--hmr`을 주면 결과를 `aist_fps30.json`에 덮어쓰므로, gvhmr이 아닌 이름이면 `aist_fps30_<이름>.json`에 쓰고 요약 표와 그림은 건드리지 않게 한다. 고친 뒤 `--hmr gvhmr`을 다시 돌려 저장된 `aist_fps30.json`과 숫자가 같은지 확인한다.
- `scripts/s29_gemx_eval.py`: GEM-X와 GVHMR, MediaPipe의 시퀀스 짝 비교와 높이 복원 확인을 해서 `results/capture/gemx.json`, `gemx.md`에 쓴다.

### 지표 (s17과 같은 정의)
- MPJPE(카메라 기준, 엉덩이 중심, 몸 12관절) [mm], PA-MPJPE [mm], 가속도 오차 [m/s²], 골반 높이 RMSE(시퀀스 중앙값을 뺀 뒤) [cm]. 구간별 값(fast, rot)도 같이 적는다.
- MediaPipe가 검출한 프레임에서만 비교한다(실험 H와 같음).
- 처리 시간(초/프레임, 30fps 프레임 기준)과 피크 VRAM. GVHMR 시간은 실험 H의 기록을 참고로만 쓴다(그때는 코랩이라 같은 조건이 아니다).

### 가설과 판단 기준
- 가설: GEM-X는 MediaPipe(126mm)보다 낫고 GVHMR(85.1mm)보다 나쁘다.
- 판단: 시퀀스마다 차이(GEM-X − MediaPipe 원본, GEM-X − GVHMR)를 구해 평균과 부트스트랩 95% 구간(시퀀스 단위 1만 번, 시드 0, s17의 `paired`)을 본다. GEM-X − MediaPipe의 구간이 0 아래이고 GEM-X − GVHMR의 구간이 0 위이면 가설대로다. 구간이 0을 지나면 "차이를 확인하지 못했다"로 적는다. 판단은 MPJPE(카메라 기준)로 하고 나머지 지표는 같이 적기만 한다.

### 높이 복원 (평가 다음에 한 번만)
- `s22_hybrid.py`의 G0(추정기 단독)과 Ga2(추정기 자신의 관절을 화면에 투영한 2D로 높이 복원)만 GEM-X 출력에 적용한다. s22의 기본 동작은 바꾸지 않고, s29에서 관절 대응만 SOMA용으로 바꿔 s22의 평가 함수를 부른다.
- 지표: 골반 높이 RMSE, 시퀀스 짝 차이 Ga2 − G0의 평균과 부트스트랩 95% 구간. 구간 전체가 0 아래면 "높이 복원이 두 번째 추정기에서도 통한다"로 적는다. 구간이 0을 지나거나 위면 그렇게 적는다.
- 참고로 실험 G에서 GVHMR에 같은 비교를 했을 때의 숫자를 옆에 적는다.

### 멈춤 규칙
- 설치가 17:48까지 안 되면 멈추고 막힌 지점을 적는다.
- GEM-X 설정(초점거리, 검출기, 카메라 모드)은 결과를 보고 바꾸지 않는다. 영상이 실패하면 실패한 대로 적고, 고칠 때는 이유와 전후를 같이 적는다.
- 한 번에 하나만 바꾼다: 추정기 비교(GEM-X 단독) 다음에 높이 복원.
- `data/gemx_out`이 150MB를 넘으면 관절 좌표만 올린다. 끝나면 AIST 영상과 임시 폴더를 지운다.

## 설치 기록 (2026-12-04)

- 결과: 네이티브 Windows 11에서 설치됐다. WSL2와 Docker는 쓰지 않았다. 14:48에 시작해서 15:20에 첫 영상(AIST++ gHO_sBM_c01_d21_mHO5_ch10, 213프레임)을 돌렸으니 32분 걸렸다. 그중 대부분은 가중치 내려받기(약 7.5GB)였다.
- 환경: `C:\3DMoCap\gemx_env` (Python 3.11.9, venv). torch 2.11.0+cu128(CUDA 12.8), numpy 2.4.6, transformers 5.3.0, py-soma-x 0.3.3, usd-core 26.11, warp-lang 1.20.0, cholespy 2.2.0, onnxruntime 1.32.0(CPU, 사람 검출기용), opencv-python-headless 4.14.0. GEM-X 커밋 4aef145, `gem` 0.1.0.
- 명령 (GEM-X 폴더에서):

```
py -3.11 -m venv ..\gemx_env
..\gemx_env\Scripts\python -m pip install --upgrade pip            (GVHMR 설치 때 옛 pip이 인증서 문제로 실패한 적이 있어서 먼저 26.3으로 올림)
..\gemx_env\Scripts\python -m pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
..\gemx_env\Scripts\python -m pip install -e ".[video]" huggingface_hub truststore imageio-ffmpeg
copy (imageio-ffmpeg의 ffmpeg 9.0.2 실행 파일) ..\gemx_env\Scripts\ffmpeg.exe     (GEM-X가 PATH의 ffmpeg를 부름)
hf_hub_download("nvidia/GEM-X", body_s240000.ckpt, vitpose.pth, motion_native77_e774_s292175.ckpt, motion_stats_raw.npz,
                body_video_native77.yaml, motion_native77.yaml, body_config.json) → weights/
hf_hub_download("nvidia/SOMA-X", SOMA_neutral.npz, SOMA_template_rig.usda, SOMA_procedural_transforms.json, revision v0.3.3) → assets/soma/
curl OpenMMLab yolox_x_8xb8-300e_humanart-a39d44ed.zip → end2end.onnx를 weights/yolox_humanart.onnx로
```

- 막혔던 점: `hf download` 명령이 SSL 인증서 확인 실패(회사망)로 안 됐다. Python에서 `truststore.inject_into_ssl()`로 윈도우 인증서 저장소를 쓰게 하고 `hf_hub_download`로 받았다. ffmpeg가 PATH에 없어서 imageio-ffmpeg에 들어 있는 실행 파일을 가상환경 Scripts 폴더에 `ffmpeg.exe`로 복사했다. 이 두 가지 말고는 문서대로 됐다(usd-core, cholespy, warp-lang 모두 윈도우용 휠이 있었다).
- 가중치 확인용 sha256 앞 16자리: body_s240000.ckpt e244d27f2834eb63, motion_native77_e774_s292175.ckpt c7790f4587e518bc, vitpose.pth 8e3eec71dbd6bb74, motion_stats_raw.npz b7719b634e0fc1f0, yolox_humanart.onnx 8e9ea96a176bd485. Hugging Face 저장소 리비전: nvidia/GEM-X b111f2d, nvidia/SOMA-X v0.3.3(d281db2). 손 모델(EgoHand)과 메시 보정(correctives_model.pt)은 받지 않았다.
- 라이선스: GEM-X 코드 Apache-2.0, GEM-X 가중치 NVIDIA Open Model License, SOMA-X 자산 Apache-2.0(Hugging Face 모델 카드 기준), 사람 검출기 YOLOX(OpenMMLab, Apache-2.0). 가중치와 자산은 저장소에 올리지 않았다.
- 첫 영상에서 확인한 것: GEM-X 세계 좌표는 이미 y가 위였다(머리 − 발 = y 방향 +1.2m). 카메라 좌표는 OpenCV 방향(y 아래)이고, 왼쪽 어깨가 화면 오른쪽(+x)에 있었다. 초점거리는 2202.9px(1920×1080의 대각선)로 GVHMR npz의 K와 같았다. 그래서 세계 좌표는 돌리지 않고 그대로 저장했다.

## s17 수정 확인
- `--hmr`에 gvhmr이 아닌 이름(gemx)을 주면 결과를 `aist_fps30_<이름>.json`에 쓰고 요약 표(`summary.md`)와 그림은 다시 만들지 않게 했다(6줄). 고친 뒤 `--hmr gvhmr`을 다시 돌린 json은 저장된 `aist_fps30.json`과 모든 숫자가 같았다(차이 0, 16초).
- 이때 같이 다시 만들어진 `summary.md`는 4줄이 달랐다(기울기 각도 표의 '낮아진 시퀀스 수'와 0.0의 부호). json이 같으므로 표를 만드는 코드 쪽 문제로 보이고 이번 수정과는 관계없다. 저장소의 `summary.md`와 그림은 원래대로 되돌려 두었다.
