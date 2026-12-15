# GEM-X 움직이는 카메라 모드 확인

colab/gemx_batch.py는 GEM-X 설정의 camera.mode를 static으로 고정해 왔다. 카메라가 사람을 따라 돌거나 줌하는 유튜브 영상에서는 화면 속 움직임이 카메라 움직임인지 사람 움직임인지 구분하지 못해, 세계 좌표 경로와 그 위의 발 미끄러짐 보정이 틀어질 수 있다. GEM-X에 움직이는 카메라를 다루는 모드가 있는지 조사하고, 쓸 수 있으면 고정 카메라에서 나빠지지 않는지, 움직이는 카메라에서 나아지는지 정답이 있는 영상으로 확인한다.

## 1. 조사 (코드 변경 없음, 2026-12-06)

본 GEM-X 저장소는 C:/3DMoCap/GEM-X, 커밋 4aef145("Add optional ViPE camera inference for Motion video")다.

### camera.mode 값

gem/inference/body_video.py의 build_body_conditions가 camera.mode를 읽는다. 설정에 값이 없으면 background다. 배포 설정 weights/body_video_native77.yaml에도 `camera: mode: background`라고 적혀 있다. 즉 GEM-X 기본은 background이고, 우리는 지금까지 이것을 static으로 바꿔 돌렸다. 넣을 수 있는 값은 네 가지다(docs/DEMO.md 표, gem/inference/camera_motion.py).

| 값 | 하는 일 | 추가로 필요한 것 |
|---|---|---|
| static | 모든 프레임의 카메라 회전을 단위 행렬로 둔다. 카메라 각속도 조건이 0이다 | 없음 |
| background | 배경 특징점으로 프레임 간 카메라 회전을 추정한다 (아래) | OpenCV(SIFT, FLANN, findHomography), SciPy(Slerp). 둘 다 GEM-X 기본 의존성이고 gemx_env에 이미 있다(opencv 4.14). 가중치 없음 |
| provided | 설정의 camera.rotations 파일(정규화된 30fps 영상의 프레임마다 R_w2c, T×3×3)을 그대로 쓴다 | 회전 파일 |
| vipe | 외부 프로그램 ViPE(nv-tlabs/vipe)를 따로 실행해 프레임별 카메라 회전과 내부 파라미터(초점거리)를 받는다 | ViPE 설치(별도 환경), CUDA 확장 빌드(nvcc), 깊이 사전 모델 가중치 |

어느 모드든 카메라 추정이 실패하면 오류를 내고 멈춘다. static으로 몰래 바꾸지 않는다.

### background 모드가 하는 일

gem/inference/camera_motion.py의 estimate_camera_rotations.

1. 프레임마다 흑백으로 바꿔 절반 크기로 줄이고, 주인공 사람의 신뢰도 0.5 넘는 2D 관절(native77)의 볼록 껍질을 몸 크기의 3.5%만큼 부풀려 가린다. 다른 사람은 가리지 않는다.
2. 남은 배경에서 SIFT 특징점을 찾고, 앞 프레임과 FLANN으로 짝지은 뒤 Lowe 비율 0.7로 거른다.
3. RANSAC(2px)으로 호모그래피 H를 맞추고, K⁻¹HK의 극분해(SVD로 가장 가까운 회전)로 프레임 간 회전을 구해 누적한다. 짝이 8개 미만인 프레임은 건너뛰고 Slerp로 채운다.
4. 1초(30프레임) 넘게 추정을 못 하거나, 처음·끝 프레임에서 못 하면 오류를 낸다.

이 모드는 회전만 추정한다. 코드 주석에도 '근사적인 회전 전용 추정기'이고 카메라 이동, 전경 움직임, 초점거리 변화(줌)가 결과에 영향을 줄 수 있다고 적혀 있다. 초점거리는 모든 모드에서 고정이다(화면 대각선 길이, vipe만 예외). 추정한 회전은 각속도(cam_angvel, 6D)로 바뀌어 동작 네트워크의 조건으로 들어간다. 그래서 바뀌는 것은 GEM-X 출력 자체(카메라 좌표·세계 좌표 관절)다. 회전 행렬 R_w2c는 run_body_video 결과의 camera 항목에 담겨 돌아온다.

### vipe 모드

GEM-X의 gem/inference/vipe.py는 ViPE 실행 파일을 subprocess로 부르기만 하고, ViPE 파이썬 패키지는 import하지 않는다. GEM-X 문서(docs/VIPE_CAMERA.md)는 ViPE를 별도 환경에 설치하라고 하고, ViPE는 설치할 때 CUDA 확장을 nvcc로 빌드한다(conda 환경 cu128, nvcc 12.8). 공개 문서만 보면 Windows를 지원하는지는 나와 있지 않고, 명령은 모두 리눅스 셸 기준이다. 배포된 GEM-X 동작 모델은 ViPE의 회전과 초점거리만 쓰고, 이동과 깊이는 쓰지 않는다.

### 라이선스

- GEM-X 코드: Apache-2.0. 일부 손 처리 파일과 원본 카메라 복원 함수만 OpenMDW-1.1(ATTRIBUTIONS.md). 가중치는 각자의 조건(THIRD_PARTY_LICENSES.md에 적은 NVIDIA Open Model License, SAM License).
- background 모드: GEM-X 코드(Apache-2.0)와 OpenCV(Apache-2.0, SIFT는 특허가 2020년에 끝나 4.4부터 본 패키지에 들어 있다), SciPy(BSD-3-Clause)만 쓴다. 새 가중치는 없다. 비상업 조건 부품이 없다.
- vipe 모드: ViPE 코드는 Apache-2.0이지만, ViPE README는 포함한 제3자 코드 중 Unik3D를 CC BY-NC-SA 4.0(비상업)이라고 적는다. 기본 pose_only_long 파이프라인은 MoGe-2 깊이 사전 모델을 쓰고, 선택 부품 MetricTrail 가중치는 NVIDIA 비상업 라이선스로 나올 예정이라고 적혀 있다. 어느 부품이 어느 파이프라인에서 실제로 쓰이는지는 문서만으로 확인하지 못했다.

### 결정

움직이는 카메라 모드로 background를 확인한다. 비상업 부품이 없고, 추가 설치·가중치가 없다. vipe는 이번에 쓰지 않는다. 별도 CUDA 빌드 환경이 필요하고 Windows 지원이 확인되지 않으며, 비상업 라이선스 부품이 섞일 수 있어서다. background는 회전만 추정하므로 좌우로 따라가는(팬) 카메라에는 맞고, 줌에는 맞지 않을 것으로 예상한다. 이 예상도 아래 세트 B에서 확인한다.

## 2. 계획 (결과를 보기 전에 적고 커밋)

### 코드

- colab/gemx_batch.py에 `--camera-mode {static, background}`를 만든다. 기본은 static이라 결과가 전과 같아야 한다. 확인으로 AIST++ 영상 2개를 새 코드의 static으로 다시 돌려 data/gemx_out/aist의 joints_incam, joints_global과 비트 단위로 같은지 본다(GEM-X가 결정적이지 않으면 차이 크기를 적는다).
- 출력 npz에 camera_mode를 저장한다. background이면 GEM-X가 돌려준 프레임별 회전 camera_R_w2c (T,3,3)과 진단(camera_skipped_frames 건너뛴 프레임 수, camera_max_gap 보간한 가장 긴 구간 프레임 수)도 저장한다. --chunk-sec 조각으로 나눈 영상은 run_chunks가 카메라 항목을 돌려주지 않으므로 camera_mode만 저장한다. run_chunks는 PC B가 고치므로 건드리지 않는다.
- background 추정이 실패한 영상(GEM-X가 오류를 냄)은 저장하지 않고 log.csv와 화면에 실패로 적은 뒤 다음 영상으로 넘어간다. 실패한 영상 수도 결과로 적는다.
- mocap/run.py에 `--camera {static, background}`(기본 static)를 넣어 gemx_batch에 넘긴다. static이 아니면 GEM-X 결과를 work/gemx_<모드>에 따로 두어 static 결과와 섞이지 않게 하고, report.json에 camera_mode를 적는다. 후처리 코드(mocap/postprocess.py, scripts의 후처리 함수)는 바꾸지 않는다.

### 평가 스크립트

scripts/s81_camera_eval.py를 새로 만든다. 시퀀스마다 GEM-X npz를 mocap/postprocess.solve(규칙 ce, C1, F1, 지금 run.py와 같은 설정)로 후처리하고 정답과 비교한다. 프레임 맞추기, 정답 카메라 좌표, 지표 정의는 s22.evaluate와 s71과 같다.

- MPJPE, PA-MPJPE [mm]: 엉덩이 중심, 몸 12관절, 카메라 기준(s22와 같이 프레임별 세계→카메라 회전으로 돌린 GEM-X 관절). 가속도 오차 [m/s²].
- 골반 높이 RMSE [cm]: solve 뒤 세계 좌표 (s17.height_metrics, 시퀀스 중앙값을 뺀 뒤).
- 발 미끄러짐 [cm/s]: 정답 디딤 프레임의 발목 수평 속도(s22.foot_slide, s71과 같은 정의). GEM-X 그대로(raw)와 solve 뒤 둘 다.
- 골반 수평 경로 오차 [cm]: 골반 수평 경로를 정답에 회전·이동으로 맞춘 뒤 RMSE(s36.rigid2d_rmse, s71의 이동 경로 RMSE와 같음). raw와 solve 뒤 둘 다.
- 디딤 판정 C1의 정밀도·재현율(s70.counts), 고정 카메라로 판정된 프레임 비율(s70.static_frames).
- 세트 B에서만: background가 추정한 회전과 실제 가상 카메라 회전(아래)의 차이 [도].
- 짝 비교: background − static을 시퀀스 단위 부트스트랩 95% 구간(s17.paired, 1만 번, 시드 0)으로.

### 세트 A: 고정 카메라에서 나빠지지 않는지

AIST++ 처음 30시퀀스(data/aist_gt/subset.txt, data/gemx_out/aist와 같은 c01 영상). static은 기존 data/gemx_out/aist 결과를 쓰고(위 확인으로 같음을 보인 뒤), background만 새로 돌린다. MediaPipe 2D는 기존 data/aist_keypoints/fps30.

기준: background − static의 MPJPE 짝 차이 구간 상한 ≤ +1mm, 골반 높이 RMSE 짝 차이 구간 상한 ≤ +0.2cm.

### 세트 B: 움직이는 카메라 흉내 (정답 있음)

같은 30개 영상의 원본 1920×1080 60fps 화면에서 프레임마다 움직이는 창을 잘라 1280×720 60fps 영상을 만든다(scripts/s80_virtual_pan.py, 저장소에 넣음). 프레임 수와 프레임 번호가 원본과 같아서 정답, MediaPipe 프레임 맞추기가 그대로 된다.

- 사람 상자: 정답 3D 관절 17개를 정답 카메라로 투영한 상자에 위로 키의 15%(머리), 아래로 5%, 옆으로 10%를 더한다.
- 팬(pan): 창 크기 1280×720 고정(크기 변화 없음). 세로 위치는 시퀀스마다 고정(사람 상자 세로 중심의 중앙값에 맞추되 화면 안). 가로 위치 x0(t) = (사람 상자 가로 중심을 1초 가우시안으로 다듬은 것 − 640) + 200px × s(t). s(t)는 주기 2~6초에서 고른 사인 3개(무작위 위상)의 합을 최대 절댓값 1로 맞춘 곡선이다. 그 뒤 사람 상자가 창 안에 들고 창이 화면 안에 있도록 자르고, 0.25초 가우시안으로 다시 다듬고 다시 자른다.
- 줌(zoom): 창 가로 w(t) = w_lo + (1920 − w_lo) × (0.5 + 0.5 s₂(t)), s₂는 주기 3~8초 사인 3개의 합. w_lo = max(1152, 사람 상자 높이 최대 × 1.1 × 16/9), 세로는 w×9/16. 창 가운데는 1초로 다듬은 사람 상자 가운데를 따르되 화면 안으로 자른다. 잘라낸 창을 1280×720으로 줄인다(INTER_AREA). 확대 배율은 최대 약 1.67배.
- 시드: 시퀀스 번호와 종류(팬 0, 줌 1)로 numpy default_rng를 고정한다. 창 위치는 <영상 이름>_crop.npz에 프레임마다 저장한다.
- 정답 쪽 가상 카메라: 잘라낸 영상은 주점이 창 가운데인 카메라처럼 보인다. 창 가운데를 지나는 원본 카메라 광선이 광축이 되도록, 기울기(roll) 없는 최소 회전 R_v(t)를 원본 카메라에 곱한 것을 가상 카메라로 본다. MPJPE의 정답 카메라 좌표는 이 R_v(t)로 돌린다. 줌의 초점거리 변화는 엉덩이 중심 MPJPE에 들어가지 않는다. 세계 좌표 정답은 그대로다.
- MediaPipe 2D: 잘라낸 영상에서 다시 돌리는 대신, 원본 MediaPipe 2D를 창 좌표로 옮긴다(u' = (u − x0)·1280/w, v' = (v − y0)·720/h). 가시도는 그대로.
- 네 경우(팬·줌 × static·background)를 모두 GEM-X로 돌린다. 사람 고르기(--boxes-from)는 쓰지 않는다(AIST++는 한 사람).

기준(팬, 줌 따로 판정): background − static의 골반 수평 경로 오차와 발 미끄러짐 짝 차이 구간 상한이 모두 < 0, MPJPE 짝 차이 구간 상한 ≤ +1mm. 경로 오차와 발 미끄러짐은 solve 뒤 값으로 판정하고, raw 값은 원인 설명용으로 적는다.

### 세트 C: 실제 발차기 (정답 없음, 참고)

sources.csv에서 use=yes인 구간을 s0과 같은 설정(720p mp4)으로 받아, 카메라가 가장 많이 움직이는 5개를 고른다. 고르는 방법: 30fps로 다시 쓴 영상에서 5프레임마다 다음 프레임과의 Farneback 광류를 가로 320px로 줄인 흑백에서 구하고, data/gemx_boxes/sel의 사람 상자(1.3배로 키움) 밖 화소의 광류 크기 중앙값을 화면 너비 대비 %/초로 바꾼다. 영상마다 이 값의 중앙값이 큰 순서로 5개. 상자 파일이 없는 영상은 후보에서 빼고 적는다. 고른 5개를 mocap/run.py로 --camera static과 background 두 번 돌려(MediaPipe, 사람 고르기 결과는 같이 씀) BVH, _preview.mp4, report.json을 비교한다. 정답이 없으니 참고로만 둔다. 유튜브가 다운로드를 막으면 그 사실을 적고 세트 C는 받은 영상만으로 한다.

### 3단계 정리 계획

- 기준을 모두 넘으면(세트 A, B 팬, B 줌) 기본값을 background로 바꾸자고 결과 md에 제안만 하고, 기본값은 바꾸지 않는다.
- 후처리 중 고정 카메라를 가정한 부분이 움직이는 모드에서 어떻게 되는지 세트 B 결과로 적는다. 높이 복원의 화면 바닥선(3초 창), C1의 2D 발 속도(고정 카메라 판정 static_frames로 켜고 끔), static_frames 비율. 후처리 코드는 바꾸지 않는다.
- 결과: results/capture/mocap_camera.md, .json, 그림 results/figures/mocap_camera.png.
- AIST 영상, 잘라 만든 영상, 발차기 영상과 이번에 새로 만든 GEM-X npz는 커밋하지 않고 끝나면 지운다.

## 결과 (2026-12-07)

results/capture/mocap_camera.md, .json, results/figures/mocap_camera.png에 적었다.
- 세트 A는 통과했다.
- 세트 B 팬은 발 미끄러짐 기준, 줌은 경로 오차와 발 미끄러짐 기준을 넘지 못했다.
- 그래서 기본값을 바꾸자는 제안은 하지 않았다.
