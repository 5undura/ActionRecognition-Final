# 사람 고르기 단계(s60) 빠르게 하기

> 12/9 이전의 기록이다. 여기 나오는 발차기 영상 수(31·34개 등)와 분류기 숫자는 태권도 영상만으로 데이터셋을 바꾸기 전 것이다. 새 데이터(32영상) 숫자는 `docs/report_draft.md`에 있다. AIST++·MADS처럼 정답이 있는 데이터의 숫자는 데이터셋 변경과 관계없다.

## 목적

mocap/run.py 전체 시간의 60~70%가 사람 고르기 단계(scripts/s60_person_track.py)였다 (results/capture/mocap_cli_check.md). 저장된 data/gemx_boxes/sel/person_track.csv 를 보면 발차기 31개 영상 37,728프레임의 검출에만 9,783초, 프레임당 0.26초가 걸렸다. RTX 5090에서 YOLOX-X를 돌린 속도로는 너무 느려서 ONNX 검출기가 CPU에서 돌았다고 의심했다. 원인을 재고, 결과가 바뀌지 않는 방법부터 적용했다.

## 기준

2단계(결과가 바뀌지 않아야 하는 방법)의 통과 기준은 다음 세 가지를 모두 만족하는 것이다. 비교 대상은 저장된 data/gemx_boxes/sel (발차기 31개, --mp kicks --recursive)과 data/gemx_boxes/aist_sel (AIST++ 30개, --mp aist)이다.

- 고른 트랙의 상자 차이가 최대 1px 이하
- 프레임마다 source 값이 같음
- 이은 트랙의 구성이 같음

GPU 연산 때문에 상자가 1px 넘게 다른 프레임이 있으면 그 프레임 수와, 그 차이가 고르기 결과를 바꿨는지 적기로 했다.

3단계(결과가 조금 바뀌어도 되는 방법, --detect-every N 과 작은 YOLOX)는 2단계 뒤에도 느릴 때만 하기로 했다.

## 방법

### 1단계. 원인 재기

GEM-X 저장소의 gem/common/detectors/yolox.py 에 있는 YOLOXONNX 는 `device="cpu"`가 기본이고, 이때 onnxruntime 세션을 CPUExecutionProvider 로 연다. `device="cuda"`를 주면 CUDAExecutionProvider 를 요구하고, 없으면 RuntimeError 를 낸다. s60 은 device 를 넘기지 않아서 CPU 로 돌았다.

gemx_env 에는 onnxruntime 1.32.0 (CPU 빌드)만 깔려 있었고 onnxruntime-gpu 는 없었다. `ort.get_available_providers()` 결과는 `['AzureExecutionProvider', 'CPUExecutionProvider']`였다. torch 는 2.11.0+cu128, Python 은 3.11.9 이다.

영상 하나(RlxAAeqyAmA_38-52.0, 420프레임)에서 s60 과 같은 순서로 단계별 시간을 쟀다. 시간이 많이 걸린 단계만 아래 표에 옮겼고, 전체 표는 results/capture/person_speed.md 에 있다.

| 단계 | CPU ms/프레임 | CUDA ms/프레임 |
|---|---|---|
| rewrite_video | 2.62 | 2.59 |
| clip_frames(normalize_video) | 1.73 | 1.80 |
| 프레임 읽기 | 2.21 | 1.99 |
| detect 전처리 | 1.29 | 1.19 |
| detect ONNX 실행 | 155.21 | 14.42 |
| detect 후처리 | 0.54 | 0.51 |
| ByteTracker.update | 2.92 | 0.86 |
| 고르기·잇기·채우기 | 0.00 | 0.00 |

CPU 에서는 ONNX 실행이 프레임당 155ms 로 전체의 약 93%였다. 의심한 원인이 맞았다. 이 측정에서 CPU 상자는 저장된 상자와 같았고(최대 0px), CUDA 상자는 최대 0.49px 달랐으며 source 는 같았다.

### 2단계. 결과가 바뀌지 않아야 하는 방법

(G) 검출을 GPU 로 했다. 같은 yolox_x.onnx (sha256 c892d7aaf1c4746d8a4d675bec669a4db4f434b4ee1efb654bc9b353379c7c55, YOLOX 0.1.1rc0 릴리스)를 CUDAExecutionProvider 로 연다. s60 에 `--providers` 옵션을 만들었고 기본값은 cpu 로 두었다.

원래 gemx_env 는 바꾸지 않았다. 대신 gemx_env 의 패키지를 그대로 쓰는 별도 venv(C:/3DMoCap/gemx_ort_env)를 만들어 onnxruntime-gpu 를 넣었다. 이 venv 는 site-packages 의 .pth 파일로 gemx_env 의 site-packages 를 덧붙인다. 최신 onnxruntime-gpu 1.32.0 은 CUDA 13 과 cuDNN 9 를 요구했다. gemx_env 의 torch cu128 에는 CUDA 12 DLL(cublas64_12, cudnn64_9)만 들어 있어서 cublasLt64_13.dll 을 찾지 못해 CUDA provider 가 켜지지 않았다. 그래서 CUDA 12 빌드인 onnxruntime-gpu 1.23.2 를 썼다. 이 빌드는 torch 를 먼저 import 해서 torch 의 CUDA 12 DLL 을 올려 두면 켜진다. 그래서 s60 은 `--providers` 가 cpu 가 아닐 때 torch 를 먼저 import 한다. GPU 드라이버는 610.88 이다.

(P) G 뒤에 남은 프레임당 비용은 읽기 2ms, 전처리 1.2ms, 후처리 0.5ms, 추적 0.9ms 정도였다. 그래서 프레임 읽기와 검출 전처리(크기 바꾸기, 패딩, float32 변환)를 별도 스레드에서 K장 앞서 해 두는 `--prefetch K` 옵션을 만들었다. 기본값은 0(끔)이다. 계산 순서와 값은 같고 일하는 스레드만 다르다. 한 번에 여러 장을 넣는 배치는 쓰지 않았다. ONNX 모델의 입력이 [1, 3, 640, 640] 으로 배치 1에 고정되어 있었고, prefetch 만으로 검출 대기 시간이 대부분 GPU 실행 시간만 남았기 때문이다.

세 가지 설정으로 발차기 31개와 AIST++ 30개를 모두 다시 돌렸다. 영상은 s0_download_sources.py 설정과 s16 download 로 저장소 밖(C:/3DMoCap/person_speed/)에 받았다. 공통 옵션은 `--rule mp --stitch` 다.

- CPU: 기본값 (예전 동작), gemx_env
- G: `--providers cuda`, gemx_ort_env
- GP: `--providers cuda --prefetch 4`, gemx_ort_env

## 결과

### 시간

| 묶음 | 영상 | 프레임 | CPU 전체 초 | G 전체 초 | GP 전체 초 | CPU ms/프레임 | GP ms/프레임 | 배수 G | 배수 GP |
|---|---|---|---|---|---|---|---|---|---|
| 발차기 | 31 | 37,728 | 6,369.9 | 795.7 | 613.3 | 168.8 | 16.3 | 8.0 | 10.4 |
| AIST++ | 30 | 10,434 | 1,960.6 | 403.9 | 321.2 | 187.9 | 30.8 | 4.9 | 6.1 |

전체 초는 영상 하나마다 작업 폴더 준비부터 npz 저장까지 잰 값을 더했다. 검출만 보면 발차기는 6,146초에서 394초(15.6배), AIST++ 는 1,760초에서 119초(14.8배)로 줄었다. 저장된 실행의 검출 시간(발차기 9,783초, AIST++ 7,609초)은 다른 작업과 GPU·CPU 를 나눠 쓰던 때의 값이라, 전후 비교에는 이번에 같은 PC 에서 다시 잰 CPU 값을 썼다. AIST++ 의 프레임당 시간이 더 긴 것은 영상이 짧고(평균 348프레임) 원본이 1080p 60fps 라서, 영상마다 하는 다시 쓰기와 정규화의 비중이 크기 때문이다. 영상별 시간은 results/capture/person_speed.md 에 있다.

### 저장된 상자와 비교

CPU 기본값은 AIST++ 30개와 발차기 30개에서 저장된 상자를 그대로(최대 0px) 재현했다. 발차기 0KcjUUnD7Fg_75-165.0 하나만 CPU 로도 재현되지 않았다. 이 영상은 트랙 번호와 source 가 프레임마다 같았지만, 상자가 1px 넘게 다른 프레임이 2,698개 중 1,747개였다(중앙값 1.36px, 최대 42.9px, 최소 IoU 0.83). 이은 트랙 하나의 겹침 점수도 0.926 에서 0.925 로 바뀌었다. 코드가 같은데 이 영상만 다르므로, 다시 받은 영상의 화소가 예전에 받은 것과 다르다고 판단했다. 그래서 G 와 GP 는 저장된 상자와도 비교하고, 같은 영상으로 새로 돌린 CPU 출력과도 비교했다.

| 설정 | 묶음 | 비교 대상 | 고른 트랙 상자 최대 차이 | 1px 넘는 프레임 | source 같음 | 트랙 구성 같음 |
|---|---|---|---|---|---|---|
| CPU | 발차기 | 저장된 상자 | 42.9px | 1,747 (0KcjUUnD7Fg 하나) | 예 | 점수 반올림 1곳만 다름 |
| CPU | AIST++ | 저장된 상자 | 0px | 0 | 예 | 예 |
| G, GP | 발차기 | 새 CPU 출력 | 12.0px | 44 (17개 영상) | 예 | 예 |
| G, GP | AIST++ | 새 CPU 출력 | 1.4px | 1 (1개 영상) | 예 | 예 |

G 와 GP 의 출력은 61개 파일 모두 비트 단위로 같았다. prefetch 는 결과를 바꾸지 않았다.

GPU 로 바꾸면 상자가 1px 넘게 다른 프레임이 48,162개 중 45개(0.09%) 생겼다. 가장 큰 차이는 BBSV6f2JNEA_35-59.0 의 3프레임에서 12.0px 였고, 모든 프레임의 IoU 는 0.945 이상이었다. 45개 프레임이 있는 18개 영상 모두 프레임마다 source 와 track_id 가 같았고, 고른 트랙, 이은 트랙, 버린 후보도 같았다. 상자 차이가 고르기 결과를 바꾼 영상은 없었다. 사람이 여럿 나오는 다섯 영상 중 네 개(mCq88uV_JpA_19-33, RHvPB8NLPsg_8-17, RlxAAeqyAmA_38-52, rERjXT_2xTo_54-79)는 상자 차이가 1px 이하였다. 0KcjUUnD7Fg_75-165 는 2,698프레임 중 5프레임이 1px 넘게 달랐다(최대 6.9px, 최소 IoU 0.971).

## 판정

GP(`--providers cuda --prefetch 4`)를 채택했다.

엄밀히 보면 1px 기준을 넘는 프레임이 45개 있어서 2단계 기준 중 첫째를 다 만족하지는 못했다. 하지만 이 차이는 GPU 와 CPU 의 부동소수점 계산 차이에서 나왔다. 같은 입력에서 고른 트랙, source, 이은 트랙 구성은 61개 영상 모두 같았으므로, 기준에서 정한 대로 프레임 수와 영향을 적고 채택했다. 이 정도 차이는 3단계 기준(저장된 상자와 IoU 0.9 미만인 프레임이 영상마다 1% 이하)으로 봐도 IoU 0.9 미만 프레임이 하나도 없다. 고른 트랙이 같기 때문에 GEM-X 를 다시 돌리는 확인은 하지 않았다.

3단계(N, S)는 하지 않았다. GP 뒤에 발차기 영상의 사람 고르기는 프레임당 16ms 로 줄었다. 이 중 검출 루프(읽기, 검출, 추적)가 약 10ms 이고 나머지는 영상 다시 쓰기와 정규화(rewrite_video, normalize_video)였다. 결과를 바꾸는 방법을 시험할 만큼 느리지 않다고 판단했다.

## run.py 에 넣기

mocap/run.py 는 s60 을 부를 때 `--providers cuda --prefetch 4` 를 넘긴다. s60 의 기본값은 바꾸지 않았다. run.py 는 GEM-X 단계와 사람 고르기 단계에 같은 --gemx-python 을 썼는데, 원래 gemx_env 에는 onnxruntime-gpu 가 없다. 그래서 run.py 에 두 옵션을 더했다.

- `--track-python`: s60 에 쓸 python. 기본값은 --gemx-python 이고, onnxruntime-gpu 가 깔린 환경(여기서는 gemx_ort_env)을 준다.
- `--track-providers cpu`: onnxruntime-gpu 가 없을 때 예전처럼 CPU 로 검출한다. 이때는 --prefetch 를 넘기지 않아서 s60 이 예전과 똑같이 돈다.

처음 실행에서 s60 이 GEM-X 의 normalize_video 가 부르는 ffmpeg 를 찾지 못하고 멈췄다. run.py 는 부르는 python 의 폴더를 PATH 앞에 넣는데, ffmpeg 는 gemx_env/Scripts 에만 있고 gemx_ort_env/Scripts 에는 없기 때문이다. 사람 고르기 단계를 부를 때 --gemx-python 의 폴더도 PATH 에 넣게 고쳤다.

### RlxAAeqyAmA_38-52.0 다시 돌리기

mocap/run.py 로 영상부터 BVH 까지 처음부터 다시 돌려 지난번(results/capture/mocap_cli_check.md)과 비교했다.

| 단계 | 지난번 초 | 이번 초 |
|---|---|---|
| MediaPipe | 9.2 | 9.4 |
| 사람 고르기 | 68.0 | 9.3 |
| GEM-X | 26.8 | 36.3 |
| 후처리 | 0.5 | 0.5 |
| 전체 | 105 | 56 |

사람 고르기는 68.0초에서 9.3초로 7.3배 빨라졌고, 전체는 105초에서 56초가 됐다. 전체에서 사람 고르기가 차지하는 비율은 65%에서 17%로 줄었다. GEM-X 단계는 이번 작업에서 바꾸지 않았는데 지난번보다 9.5초 길게 나왔다. 이번에는 GEM-X 실행 자체가 23초(프레임당 0.054초)였다.

보고 파일에서 고름, 이음, 보간 프레임 수(254, 113, 53), 공중 프레임(15), 왼발 디딤 비율(0.476), 경고 없음은 지난번과 같았다. 오른발 디딤 비율은 0.736 에서 0.743 으로 420프레임 중 3프레임 늘었고, BVH 왕복 오차 최대는 0.0028mm 에서 0.0040mm 가 됐다. 이 영상의 GPU 상자는 CPU 상자와 최대 0.49px 다르다. 이 차이나 GEM-X 의 실행마다의 부동소수점 차이(지난번 확인에서 관절 최대 0.002mm)가 디딤 판정 경계의 프레임을 바꾼 것으로 보인다.

## 시험

- python tests/test_person_track.py: 8개 통과. 새로 넣은 test_prefetch_same_as_plain 은 가짜 검출기로 prefetch 0 과 3 의 검출·추적 결과가 같은지 본다. GEM-X 의 ByteTracker 가 필요해서 gemx_env 에서 돌렸고 통과했다. gem 이 없는 환경에서는 건너뛴다.
- python tests/test_mocap.py: 8개 통과. test_gemx_chunk_contact_merge 와 test_gemx_chunk_align 은 gemx_env 에서도 따로 돌렸고 통과했다.

## 남은 일과 주의

- 원래 gemx_env 에는 onnxruntime-gpu 가 없다. GPU 로 돌리려면 gemx_ort_env 를 쓰거나 같은 방법으로 환경을 만들어야 한다. gemx_ort_env 는 gemx_env 의 site-packages 를 그대로 덧붙이므로, gemx_env 를 옮기거나 지우면 함께 깨진다.
- onnxruntime-gpu 1.32 는 CUDA 13 이 필요해서 지금 torch(cu128)와 함께 쓸 수 없었다. torch 를 CUDA 13 빌드로 올리기 전에는 1.23.x 로 둔다.
- 저장된 data/gemx_boxes/sel 의 0KcjUUnD7Fg 는 지금 받는 영상으로는 같은 상자가 나오지 않는다. 고른 트랙은 같다.
- 비교와 결과 정리에 쓴 작은 스크립트, 받은 영상, 출력 폴더는 저장소에 넣지 않았고 끝난 뒤 지웠다.
