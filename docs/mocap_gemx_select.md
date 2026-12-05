# GEM-X에 사람 고르기와 추적 잇기 붙이기

이 문서에만 기록한다. 보고서, README, 진행·실험·과정 문서와 기존 `mocap_*.md`는 건드리지 않는다. 다른 PC가 쓰는 `scripts/s50_*`, `docs/mocap_mads.md`도 건드리지 않는다. 최종 모델은 바꾸지 않는다.

## 왜 하는가
GEM-X에는 사람을 고르는 단계가 따로 없어서, 발차기 영상 31개 중 5개에서 MediaPipe가 잡은 사람과 다른 사람을 잡았다(`results/gemx_track_mismatch.csv`, s24 정의로 20% 넘는 영상: mCq88uV_JpA 95.2%, RHvPB8NLPsg 84.4%, RlxAAeqyAmA 48.4%, 0KcjUUnD7Fg 30.5%, rERjXT_2xTo 24.6%). GEM-X 앞에 사람 고르기와 추적 잇기를 붙여 이 문제를 없앤다. 같이, GEM-X 기본 검출기(YOLOX HumanArt, 학습 데이터 라이선스가 분명하지 않음)를 COCO로 학습한 YOLOX로 바꿔도 정확도가 유지되는지 본다.

## 1. 조사 (2026-12-06, 결과를 보기 전)

### GEM-X가 사람 상자를 받는 곳
- GEM-X 저장소(커밋 4aef145, Apache-2.0)의 motion-video 경로는 `gem/inference/body_video.py`의 `build_body_conditions`다. 여기서 `YOLOXONNX(config["detector"]["checkpoint"], ...)`로 검출기를 만들고 `detect_track(frames, detector, **config.get("tracking", {}))`(`gem/common/detectors/tracks.py`)로 상자 시퀀스를 만든다. 검출기 클래스는 코드에 `YOLOXONNX`로 고정되어 있고, 설정에서 바꿀 수 있는 것은 ONNX 파일 경로와 장치, 점수 기준뿐이다. 그래서 설정만으로 "고른 상자를 돌려주는 검출기 클래스"를 지정할 수는 없다. NVIDIA 이슈 #32 답변대로 motion-video는 이 검출기에서만 상자를 받고, 밖에서 상자를 넣는 옵션은 없다.
- `detect_track`은 프레임마다 YOLOX로 사람을 찾고 ByteTrack 방식 추적기(`gem/common/detectors/bytetrack.py`)로 트랙 번호를 붙인 뒤, 화면 넓이 합이 가장 큰 트랙 하나를 고른다(`_select_primary_track`). 그 트랙이 없는 프레임은 앞은 첫 상자, 뒤는 마지막 상자, 가운데는 직선 보간으로 채우고 화면 안으로 자른다. 이 상자(`boxes_xyxy`)를 5프레임 이동 평균으로 다듬고 1.2배 넓힌 정사각 자르기(`boxes_xys`)로 바꿔 ViTPose 2D 관절, Body Pose 특징, 카메라 추정에 쓴다. 고르는 기준이 넓이뿐이라, 화면에 더 크게 오래 나오는 다른 사람이 있으면 그 사람을 잡는다.

### 밖에서 고른 상자를 넣는 방법
- 검출기 클래스를 설정으로 바꿀 수 없으므로, `colab/gemx_batch.py`에 `--boxes-from <폴더>` 옵션을 만들어 GEM-X `body_video` 모듈이 쓰는 이름 두 개를 바꿔 끼운다. `YOLOXONNX`는 가중치를 읽지 않는 빈 클래스로, `detect_track`은 미리 고른 상자 시퀀스를 돌려주는 함수로 바꾼다. 돌려주는 상자는 GEM-X의 `smooth_boxes`, `square_crops`를 그대로 거치므로, 바뀌는 것은 어느 사람의 상자인가뿐이다. 옵션을 주지 않으면 아무것도 바꾸지 않는다.
- 상자 시퀀스는 새 스크립트 `scripts/s60_person_track.py`가 만든다. GEM-X가 보는 것과 같은 프레임(다시 쓴 30fps 영상을 GEM-X의 `normalize_video`로 한 번 더 바꾼 것, 60초가 넘는 영상은 다시 쓴 영상 그대로)에서 검출하고 추적한다. 60초가 넘어 조각으로 나눠 도는 영상(`--chunk-sec 60`)은 조각 시작 프레임만큼 밀린 상자를 넣는다. 상자 파일의 원본 프레임 번호가 gemx_batch가 다시 쓴 영상과 다르면 멈춘다.

### 이 방법이 GEM-X와 같은지 확인 (AIST++ c01, 3시퀀스)
- gBR_sBM_c01_d04_mBR0_ch01, gHO_sBM_c01_d19_mHO0_ch01, gJB_sBM_c01_d07_mJB0_ch01로 했다. s60을 GEM-X 기본 검출기(HumanArt)와 GEM-X 기본 규칙(넓이, `--rule area`, 잇기 없음)으로 돌리고, 같은 프레임에서 GEM-X의 `detect_track`을 직접 불러 상자를 비교했다(`--check-gemx`). 세 영상 모두 트랙이 하나였고 상자 차이는 최대 0.0px였다.
- 그 상자를 `gemx_batch.py --boxes-from`으로 넣어 GEM-X를 돌린 결과와 기존 GEM-X 결과(`data/gemx_out/aist`)의 관절 차이는 카메라 좌표 평균 0.0003~0.0004mm(최대 0.0029mm), 세계 좌표 최대 0.0015mm였다. GPU 연산 순서에서 오는 차이 정도라 같은 결과로 본다.
- 옵션 없이 고친 gemx_batch.py를 한 시퀀스(gHO_sBM_c01_d19_mHO0_ch01)로 돌린 결과도 기존과 최대 0.0029mm 차이였고 출력 항목도 같았다. 기본 동작은 바뀌지 않았다.
- 상자를 넣으면 GEM-X 안에서 CPU로 하던 검출을 건너뛰어 프레임당 0.06~0.09초로 빨라졌다(같은 영상을 옵션 없이 돌리면 0.44초). 대신 s60의 검출 시간(CPU, 프레임당 약 0.13~0.25초)이 따로 든다.

## 2. 계획 (실행 전에 적음, 2026-12-06)

### 쓰는 부품과 라이선스
- 검출기: Megvii YOLOX-X COCO 가중치(`yolox_x.onnx`, YOLOX 0.1.1rc0 릴리스, Apache-2.0, sha256 c892d7aa...). 저장소에는 넣지 않고 `C:/3DMoCap/yolox_coco`에 둔다. 비교용 기존 기본 검출기는 GEM-X 배포의 `yolox_humanart.onnx`(학습 데이터 HumanArt의 라이선스가 분명하지 않음).
- 검출 실행과 추적: GEM-X 저장소의 `YOLOXONNX`(Apache-2.0)와 `ByteTracker`(GEM-X 안의 ByteTrack 방식 IoU 추적기, 저장소 Apache-2.0, 파일 설명에 MIT). 둘 다 고치지 않고 불러 쓴다. ultralytics(AGPL)는 쓰지 않는다.
- 고르기·잇기·채우기: `scripts/s60_person_track.py`에 numpy로 새로 썼다(MIT). `colab/gvhmr_batch.py`(GVHMR 파생, 비상업)는 그 파일 설명에 적힌 규칙만 보고, 코드는 복사하지 않았다.

### 고르기와 잇기 규칙
- 겹침 점수: 프레임마다 같은 영상의 MediaPipe 2D 몸 12관절(어깨·팔꿈치·손목·엉덩이·무릎·발목) 중 트랙 상자(가로세로 10% 넓힘, 양쪽 5%씩) 안에 든 관절 수 / 12. MediaPipe가 사람을 못 잡은 프레임은 0. gvhmr_batch.py의 `--select-rule mp` 설명과 같은 정의다. 요청에는 "MediaPipe 2D 엉덩이 중심과의 거리"라고도 적혀 있었는데, gvhmr의 mp 규칙과 같은 정의로 하라는 쪽을 따랐다. 엉덩이 중심 거리는 평가 지표(s24)에서 쓰므로, 고르기와 평가가 같은 계산이 되지 않는 장점도 있다.
- 고르기: 트랙마다 나온 프레임의 겹침 점수를 모두 더해 가장 큰 트랙. 같으면 넓이 합이 큰 트랙.
- 잇기: 고른 트랙이 없는 프레임 구간(앞뒤 끝 포함)마다, 그 구간에 나오고 고른 트랙과 같은 프레임에 한 번도 같이 나오지 않는 트랙을 후보로 한다. 아직 못 채운 프레임 중 후보가 나온 프레임에서 겹침 점수 합과 겹침 비율(점수 / 그 프레임 수)을 구하고, 점수가 가장 큰 후보부터 겹침 비율이 0.5 이상이면 그 프레임을 그 후보 상자로 채운다. 기준에 못 미친 후보는 버리고 남은 후보로 되풀이한다.
- 그래도 빈 프레임은 GEM-X 기본과 같이 채운다(앞뒤 끝값, 가운데 직선 보간, 화면 안으로 자르기). 다듬기와 정사각 자르기는 GEM-X 함수 그대로다.
- 단위 시험: `tests/test_person_track.py`(가짜 트랙 7가지: 겹침 점수, 큰 트랙보다 MediaPipe 사람 고르기, 끊긴 같은 사람 잇기와 같이 나온 다른 사람 빼기, 겹침 비율이 낮은 후보 버리기, 잇기 끄기, 앞쪽 빈 구간과 화면 자르기, 빈 구간 찾기). 모두 통과했다.

### 비교하는 것
- AIST++ 기존 30시퀀스(`data/aist_gt/subset.txt`, 카메라 c01). 같은 시퀀스로 세 가지를 잰다.
  - (a) 기존 그대로: `data/gemx_out/aist` (HumanArt 검출기, GEM-X 넓이 규칙). 62.6mm.
  - (b) COCO YOLOX만: s60 `--detector yolox_x.onnx`의 넓이 규칙 상자(`--area-out`)를 `--boxes-from`으로 넣음 → `data/gemx_out/aist_coco`. 1절의 확인대로 GEM-X 설정에서 검출기 파일만 바꾼 것과 같다.
  - (c) COCO YOLOX + 고르기 + 잇기: s60 `--rule mp --stitch` 상자 → `data/gemx_out/aist_sel`.
- 발차기 31개 영상(train/test/test2, sources.csv에서 use=no인 세 영상 vFVL81miTgQ, VGdFB19ILq8, CeLD84vV5S0 제외, 실험 E와 같이 `--recursive --chunk-sec 60`)에 (c)를 돌려 `data/gemx_out/sel/{train,test,test2}`에 저장한다. s28의 `convert`(MediaPipe 프레임만 남김)로 `data/{raw,test,test2}_keypoints_gemx_sel`에 바꿔 넣는다. 기존 `_gemx` 폴더는 그대로 둔다.
- 발차기 영상은 `scripts/s0_download_sources.py`로 유튜브에서 다시 받았다. 34개 모두 프레임 수가 MediaPipe npz의 total_frames와 같았다. 실험 E 때 쓴 영상 파일과 인코딩이 조금 다를 수는 있다.

### 추가 확인 (파일 재다운로드 때문, 결과를 보기 전에 적음)
- 발차기 영상을 다시 받았으므로, 고르기 전후 차이가 파일 차이와 섞이지 않았는지 먼저 확인한다. 새로 받은 파일로 기존 설정 (a)(`gemx_batch.py` 기본, HumanArt 검출기, 고르기 없음, `--chunk-sec 60`)를 7개 영상에 돌린다.
  - 실험 E에서 어긋남이 20%를 넘었던 5개: mCq88uV_JpA_19-33(95.2%), RHvPB8NLPsg_8-17(84.4%), RlxAAeqyAmA_38-52(48.4%), 0KcjUUnD7Fg_75-165(30.5%), rERjXT_2xTo_54-79(24.6%).
  - 어긋남이 낮았던 정상 영상 2개: jmZgJXwHNQY_107-120(train 앞차기, 0.0%), f8G9l5L7T24_8-14(test 돌려차기, 0.0%). 짧은 영상으로 골랐다.
- 출력은 `data/gemx_out/recheck/{train,test,test2}`, s28 `convert`로 33관절로 바꿔 s24 `mismatch`로 잰다(s61이 함께 계산).
- 재현 기준: 7개 모두 실험 E 값과의 차이가 5%p 이내이고, 20% 기준으로 나눈 결과(넘음 5개, 안 넘음 2개)가 같으면 재현된 것으로 본다. 재현되면 기존 표(`results/gemx_track_mismatch.csv`)를 '전'으로 쓰고 전후 차이를 고르기 효과로 해석한다. 재현되지 않으면 나머지 24개에도 새 파일로 (a)를 돌려 31개 모두 새 파일 기준 (a) 값을 '전'으로 쓰고 그 사실을 적는다.
- 사후 분류기 비교(E2 대 E)는 31개 영상이 모두 새 파일이라, 입력 차이에 고르기 효과와 파일 차이가 함께 들어 있다. 결과에 이 점을 적는다.
- 고르기 점수 정의(gvhmr `--select-rule mp`와 같은 몸 12관절 비율)는 사용자와 확인해 확정했다. 고르기와 평가 지표(s24, 엉덩이 중심 거리)가 다른 계산인 것은 평가 지표를 직접 최적화하지 않는다는 점에서 그대로 둔다.

### 판단 기준
- 주 기준(사람 고르기): s24_track_mismatch.py의 `mismatch`(화면에서 MediaPipe 엉덩이 중심과 GEM-X 엉덩이 중심 거리가 몸길이의 0.5배를 넘는 프레임 비율)로 31개 영상을 다시 잰다. 20%를 넘는 영상이 5개에서 0~1개로 줄고, 31개 평균 어긋남 비율이 기존(`results/gemx_track_mismatch.csv`)보다 줄면 맞다.
- 회귀 확인(정확도): AIST++ 30시퀀스에서 MPJPE를 s40·s17과 같은 방법(정답을 c01 카메라 좌표로, s20의 `measure`, MediaPipe와 GEM-X가 모두 있는 프레임)으로 잰다. 짝 차이는 시퀀스 단위 부트스트랩 95% 구간(1만 번, 시드 0, s17의 `paired`).
  - R1: (c) − (a)의 구간 상한이 +1mm 이하이면 고르기를 붙여도 정확도가 나빠지지 않았다고 본다.
  - R2: (b) − (a)의 구간 상한이 +1mm 이하이면 검출기를 COCO YOLOX로 바꿔도 정확도가 유지된다고 본다.
  - (c) − (b)는 고르기·잇기만의 효과로 숫자만 적는다. PA-MPJPE도 같이 적는다.
- 고쳐지지 않은 영상(20% 초과)이 남으면 어긋난 프레임 구간과 원인(검출 실패, 트랙 끊김, MediaPipe 쪽 오류 등)을 적는다.
- 처리 시간(s60 검출, GEM-X), GPU와 환경을 적는다.

### 만드는 것
- `scripts/s60_person_track.py`: 검출, 추적, 고르기, 잇기. 상자 npz와 `person_track.csv`(영상마다 트랙 수, 넓이 트랙, 고른 트랙, 겹침 비율, 이은 프레임, 보간 프레임, 시간).
- `colab/gemx_batch.py --boxes-from <폴더>`: 주지 않으면 지금과 같다.
- `tests/test_person_track.py`.
- `scripts/s61_gemx_select_eval.py`: 발차기 변환과 어긋남 표, AIST++ (a)(b)(c) 평가. 결과 `results/capture/gemx_select.md`, `.json`, 영상별 전후 표 `results/gemx_track_mismatch_sel.csv`.

### 사후 (결과를 본 뒤 하는 것으로 표시)
- 사후: 고친 GEM-X 좌표로 분류기를 30번씩 다시 돌려 기존 E와 짝 비교한다. s2로 `data/dataset_gemx_sel`을 만들고(s2에 `--source gemx_sel` 선택지를 더한다. 기본은 그대로), `s6_cv.py --device cuda --deterministic --fold-repeats 3 --seeds 42 ... 51 --kick-from dataset`으로 E2_H1(mlp), E2_H2(cnn), E2_H3(cnn + Kimodo 합성)을 돌리고, `s20_seed_compare.py`로 E_H1~H3와 짝 비교한다. 최종 모델은 바꾸지 않는다.
