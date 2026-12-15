# mocap/run.py GPU 실행 확인 (2026-12-06)

76ec597에서 새로 만든 통합 실행 명령 `mocap/run.py`가 GPU 컴퓨터에서 영상부터 BVH까지 끝까지 도는지 영상 3개로 확인했다. 숫자는 `mocap_cli_check.json`에 모두 있다. 영상, 결과 폴더, 중간 폴더(work/)는 저장소 밖 `C:/3DMoCap/cli_check/`에 두었고 끝난 뒤 지웠다. 비교에 쓴 작은 스크립트도 저장소에 넣지 않았다.

## 환경

- Windows 11, RTX 5090 (드라이버 CUDA 13.3), AMD 8코어 CPU. 이 PC를 다른 작업이 같이 쓸 때가 있다.
- run.py: 저장소 밖에 새로 만든 Python 3.12.10 venv. requirements.txt의 버전대로 mediapipe 0.10.21, opencv-python 4.11.0.86, numpy 1.26.4, scipy 1.17.1, pandas 3.0.6, yt-dlp를 깔았다. 처음에는 pandas를 빼고 깔았는데, 후처리(mocap/postprocess.py)가 s22_hybrid → motion_post를 import 하면서 pandas가 필요해서 더 깔았다. torch는 run.py에 필요 없어서 깔지 않았다.
- GEM-X 단계: `--gemx-python C:/3DMoCap/gemx_env/Scripts/python.exe --gemx-dir C:/3DMoCap/GEM-X`.
- 검출기: `--detector C:/3DMoCap/yolox_coco/yolox_x.onnx`. 이 PC에는 없어서 YOLOX 공식 릴리스 0.1.1rc0에서 받았고, sha256이 c892d7aa...로 docs/mocap/mocap_gemx_select.md에 적힌 값과 같았다.
- 영상: AIST++ gBR_sBM_c01_d04_mBR0_ch01은 s16의 download로, 발차기 두 개는 s0_download_sources.py의 yt-dlp 설정과 cut 함수로 받았다. 프레임 수(420, 2697)가 저장소의 기존 결과와 같았다.

## 고친 것

1. mocap/run.py `call()`: GEM-X 가상환경의 python을 활성화 없이 바로 부르면 그 가상환경의 Scripts 폴더가 PATH에 없다. GEM-X의 normalize_video가 부르는 ffmpeg가 거기(gemx_env/Scripts/ffmpeg.exe)에만 있어서 사람 고르기 단계가 FileNotFoundError로 멈췄다. 하위 프로세스를 부를 때 그 python 폴더를 PATH 앞에 넣게 했다. 가상환경을 활성화하고 돌린 것과 같고, 다른 동작은 바꾸지 않았다.
2. tests/test_mocap.py: 결과 npz를 np.load로 연 채로 임시 폴더를 지워서 Windows에서 PermissionError가 났다(리눅스에서는 열린 파일도 지워진다). 읽고 바로 닫는 load_npz를 넣었다. 시험 내용은 그대로다.

- 시험: 고친 뒤 run.py용 venv에서 test_post_matches_report_setting, test_contact_c2, test_frame_step, test_run_plumbing이 통과했다. test_gemx_chunk_contact_merge는 colab/gemx_batch.py가 torch를 import 해서 gemx_env에서 따로 돌렸고 통과했다.
- 후처리 설정(C1 h 0.12, v 0.5, k 0.5, F1)과 기본 동작은 바꾸지 않았다.

## 실행 중 있었던 일

- 1번 수정 전에 돌린 첫 실행은 영상 1, 2에서 바로 멈췄는데, 영상 3의 프로세스가 백그라운드에 남아 고친 뒤의 두 번째 실행과 동시에 돌았다. 그래서 두 번째 실행의 영상 3이 겹친 임시 폴더 때문에 멈췄고, 영상 1, 2와 --no-select의 시간도 CPU·GPU를 나눠 써서 길게 나왔다(사람 고르기 436초, 491초, --no-select GEM-X 446초).
- 남은 프로세스를 모두 끄고 영상 3, --no-select, 영상 1, 2를 하나씩 다시 돌렸다. 아래 시간과 결과는 모두 다시 돌린 것이다. 겹쳐 돈 결과와 다시 돈 결과는 GEM-X 관절이 최대 0.002mm 달랐고(GPU 부동소수점 차이), 사람 상자와 디딤 프레임은 같았다.

## A. 기본 설정으로 세 영상

단계별 시간 [초] (`<이름>_run.json`)

| 영상 | 프레임 | MediaPipe | 사람 고르기 | GEM-X | 후처리 | 전체 |
|---|---|---|---|---|---|---|
| 1 AIST++ gBR_sBM_c01_d04_mBR0_ch01 (1080p 60fps → 30fps) | 360 | 10.6 | 71.1 | 31.7 | 0.5 | 114 |
| 2 돌개차기 RlxAAeqyAmA_38-52.0 (480p) | 420 | 9.2 | 68.0 | 26.8 | 0.5 | 105 |
| 3 앞차기 D01r29wCzwI_265-355.0 (720p, 90초) | 2697 | 62.9 | 427.6 | 146.5 | 0.8 | 638 |

- 사람 고르기(s60, COCO YOLOX-X + 추적)가 가장 오래 걸렸다. 프레임당 약 0.16~0.2초다.
- GEM-X 시간에는 모델을 읽는 시간이 들어 있다. 영상 3의 GEM-X 실행 자체는 129초(프레임당 0.048초), 피크 VRAM 4.3GB였다.

보고 파일(`<이름>_report.json`) 요약

| 영상 | 디딤 왼 / 오른 | 공중 프레임 | 고정 카메라 비율 | 수평 이동 최대 [cm] | BVH 왕복 오차 평균 / 최대 [mm] | 사람 고르기 (고름 / 이음 / 보간) | 경고 |
|---|---|---|---|---|---|---|---|
| 1 | 0.74 / 0.69 | 0 | 1.00 | 53.1 | 0.0008 / 0.0028 | 360 / 0 / 0 | 없음 |
| 2 | 0.48 / 0.74 | 15 | 1.00 | 31.7 | 0.0007 / 0.0028 | 254 / 113 / 53 | 없음 |
| 3 | 0.88 / 0.89 | 0 | 1.00 | 192.3 | 0.92 / 2.35 | 2697 / 0 / 0 | 조각 2개 경고 |

- 세 영상 모두 BVH(손가락 뺀 29관절), 관절 npz, 보고 파일이 나왔고 GEM-X 접촉 값(has_gemx_contact)이 들어 있었다.
- 영상 2는 MediaPipe가 420프레임 중 366프레임에서 사람을 찾았고, 보간한 53프레임은 GEM-X에서 filled_frames 53으로 이어졌다.
- 영상 3의 BVH 왕복 오차가 다른 영상(0.003mm)보다 큰 까닭을 확인했다. BVH는 관절마다 뼈 길이(오프셋)를 하나만 가지는데, GEM-X는 조각마다 몸 크기를 따로 추정한다. 조각 안에서는 오프셋의 프레임 간 흔들림이 0.0004mm, 0.0002mm였지만 두 조각의 오프셋은 최대 3.2mm(평균 0.9mm) 달랐다. 그래서 전체 흔들림(offset_spread_mm)이 1.6mm, 왕복 오차 최대가 2.35mm가 됐다. 코드 버그가 아니라 조각으로 나눈 결과라서 고치지 않았다. 보고 파일의 조각 경고에 뼈 길이 차이도 같이 적으면 좋겠다.

## B. 영상 1 --no-select

| 단계 | 시간 [초] |
|---|---|
| MediaPipe | 10.6 |
| GEM-X (기본 검출·고르기 포함) | 91.6 |
| 후처리 | 0.5 |
| 전체 | 103 |

- 디딤 왼 0.72, 오른 0.68, 공중 0, 수평 이동 최대 25.8cm, BVH 왕복 오차 최대 0.003mm, 경고 없음.
- 사람 고르기를 건너뛰는 대신 GEM-X 안에서 1080p 영상에 기본 검출기(yolox_humanart)와 추적을 돌려서, GEM-X 단계가 상자를 받을 때(31.7초)보다 약 60초 길었다.

## C. 비교

관절 (같은 원래 프레임끼리, MediaPipe 33이 아니라 GEM-X SOMA 77관절 거리)

| 비교 | 프레임 | joints_incam 평균 / 최대 [mm] | joints_global 평균 / 최대 [mm] |
|---|---|---|---|
| 영상 1 기본 vs data/gemx_out/aist_sel | 360 | 0.0003 / 0.0029 | 0.0003 / 0.0012 |
| 영상 1 --no-select vs data/gemx_out/aist | 360 | 0.0003 / 0.0024 | 0.0002 / 0.0014 |

- 두 경로 모두 저장소의 기존 결과와 0.00x mm 수준으로 같았다. run.py가 사람 고르기 경로(s60 → --boxes-from)와 기본 경로를 기존 배치 실행과 같게 부른다.

접촉 로짓 (static_conf_logits, data/gemx_contact/aist와 비교)

| 비교 | 로짓 차이 평균 / 최대 | 확률 차이 평균 / 최대 |
|---|---|---|
| 영상 1 --no-select | 0 / 0 | 0 / 0 |
| 영상 1 기본 (사람 고르기) | 0.57 / 2.69 | 0.034 / 0.55 |

- data/gemx_contact/aist는 GEM-X 기본 검출로 만든 것이라 --no-select 쪽과 같아야 하고, 실제로 저장된 float32 값까지 같았다. 기본(사람 고르기) 쪽은 GEM-X에 들어가는 사람 상자가 달라서 접촉 값도 달라진다.

영상 2 사람 상자 (work/boxes vs data/gemx_boxes/sel/train/tornado_kick/RlxAAeqyAmA_38-52.0.npz)

- 420프레임 모두 상자 차이 0px, track_id 같음, source도 같았다(고름 254, 이음 113, 보간 53).
- run.py가 MediaPipe를 새로 뽑았지만(366프레임 검출) 고른 트랙이 바뀌지 않았다. 다른 프레임이 없어서 원인을 따로 적을 것이 없다.

영상 3 조각

- report.json에 "60초 넘는 영상이라 GEM-X를 조각 2개로 나눠 돌렸다" 경고가 있었다.
- chunk_starts [0, 1197], 겹친 303프레임의 관절 거리 중앙값 5.7mm(최대 35.5mm).
- static_conf_logits 2697프레임 = 관절 2697프레임.
- 참고: 저장소의 data/gemx_out/train/front_kick/D01r29wCzwI_265-355.0.npz는 조각 시작이 [0, 897]이고 사람 상자 없이 기본 검출로 만든 예전 결과라서, 이번 결과와 세계 좌표가 평균 58cm 달랐다. 조각 나누기와 검출이 모두 달라 같은 값이 나올 수 없는 비교라서 판단에는 쓰지 않았다.

영상 1 디딤 판정 c1 vs c2 (`--from-gemx ... --contact c2`로 후처리만 다시)

| 판정 | 디딤 왼 | 디딤 오른 | 수평 이동 최대 [cm] |
|---|---|---|---|
| c1 (기본) | 0.742 | 0.692 | 53.1 |
| c2 (GEM-X 접촉 확률 > 0.25) | 0.664 | 0.731 | 33.7 |

- 프레임 일치율은 왼발 0.82, 오른발 0.91이었다. 왼발은 c1만 디딤으로 본 프레임이 47개, c2만 19개였고, 오른발은 각각 9개, 23개였다.
- --from-gemx 경로도 경고 없이 돌았고 BVH 왕복 오차 최대는 0.003mm였다.

## D. 저장소에 넣은 것

- results/bvh/mocap_cli/RlxAAeqyAmA_38-52.0.bvh, RlxAAeqyAmA_38-52.0_report.json (영상 2, 기본 설정. 보고 파일의 경로는 work/ 아래 상대 경로로 바꿨다)
- 이 파일과 mocap_cli_check.json
- 2026-12-07: 예시 BVH 두 개(RlxAAeqyAmA_38-52.0, D01r29wCzwI_265-355.0)를 그날 run.py 기본 설정(높이 규칙 ce, --shared-shape S2, --align-chunks, 배경 움직임 단계, m0·p0)으로 다시 만들었다. 위 표의 숫자는 처음 확인 때 것이다. 이때 postprocess.process 의 뼈대 반복문 변수가 경로 인자 path 를 덮어써 배경 파일이 있으면 멈추는 문제를 찾아 고쳤다(tests/test_mocap.py test_post_bg_option 에 추가)

## 남은 것

- 사람 고르기 단계가 전체 시간의 60~70%를 차지한다. 짧은 영상은 2분 안에 끝나지만 90초 영상은 10분 걸렸다.
- 60초 넘는 영상은 조각마다 뼈 길이가 달라 BVH 하나로는 mm 단위 오차가 남는다(위 A 참고).
