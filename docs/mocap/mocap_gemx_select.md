# GEM-X에 사람 고르기와 추적 잇기 붙이기

> 12/9 이전의 기록이다. 여기 나오는 발차기 영상 수(31·34개 등)와 분류기 숫자는 태권도 영상만으로 데이터셋을 바꾸기 전 것이다. 새 데이터(32영상) 숫자는 `docs/report_draft.md`에 있다. AIST++·MADS처럼 정답이 있는 데이터의 숫자는 데이터셋 변경과 관계없다.

이 문서에만 기록한다. 보고서, README, 진행·실험·과정 문서와 기존 `mocap_*.md`는 건드리지 않는다. 다른 PC가 쓰는 `scripts/s50_*`, `docs/mocap/mocap_mads.md`도 건드리지 않는다. 최종 모델은 바꾸지 않는다.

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

## 3. 결과

### 추가 확인 (파일 재다운로드) 결과
- 새로 받은 파일로 기존 설정 (a)를 7개 영상에 돌렸다(2026-12-06 00:57~02:51, 다른 작업과 GPU를 나눠 써서 1.1~1.2 s/프레임).

| 영상 | 실험 E | 새 파일 (a) | 차이 |
|---|---|---|---|
| mCq88uV_JpA_19-33 | 95.2% | 95.2% | 0.0%p |
| RHvPB8NLPsg_8-17 | 84.4% | 84.4% | 0.0%p |
| RlxAAeqyAmA_38-52 | 48.4% | 48.4% | 0.0%p |
| 0KcjUUnD7Fg_75-165 | 30.4% | 30.6% | +0.2%p |
| rERjXT_2xTo_54-79 | 24.6% | 24.6% | 0.0%p |
| jmZgJXwHNQY_107-120 | 0.0% | 0.0% | 0.0%p |
| f8G9l5L7T24_8-14 | 0.0% | 0.0% | 0.0%p |

- 7개 모두 차이가 5%p 이내이고 20% 기준으로 나눈 결과도 같아서, 미리 정한 기준으로 재현됐다. 그래서 기존 표(`results/gemx_track_mismatch.csv`)를 '전'으로 쓰고, 전후 차이를 고르기 효과로 해석한다.

### 발차기 31개 영상 (주 기준)
- s61로 `data/gemx_out/sel`을 33관절로 바꿔 `data/{raw,test,test2}_keypoints_gemx_sel`에 저장하고, s24 어긋남 비율을 기존 표와 비교했다. 영상별 표는 `results/gemx_track_mismatch_sel.csv`와 `results/capture/gemx_select.md`에 있다.
- 20%를 넘는 영상이 5개에서 1개로 줄었고, 31개 평균은 10.3%에서 1.3%로 줄었다. 미리 정한 주 기준(0~1개, 평균 감소)을 만족했다.

| 영상 | 기존 | 고르기 | 고른 트랙이 넓이 트랙과 다름 | 이은 프레임 | 보간 프레임 |
|---|---|---|---|---|---|
| mCq88uV_JpA_19-33 | 95.2% | 0.0% | 아니오 | 0 | 0 |
| RHvPB8NLPsg_8-17 | 84.4% | 15.6% | 예 | 0 | 48 |
| RlxAAeqyAmA_38-52 | 48.4% | 21.3% | 예 | 113 | 53 |
| 0KcjUUnD7Fg_75-165 | 30.4% | 0.2% | 아니오 | 1054 | 0 |
| rERjXT_2xTo_54-79 | 24.6% | 1.3% | 아니오 | 503 | 0 |
| fxLBRXaq0Vs_3-28 | 16.8% | 0.9% | 예 | 586 | 3 |

- 나빠진 영상은 없었다. 나머지 25개는 같거나 줄었다(aWjz5NgzhTw 8.9→1.4%, PrAARwust9M 6.8→0.1%, qSnCZkCyn4A 2.1→0.0%).
- 무엇이 고쳤는지는 영상마다 다르다. mCq88uV_JpA는 고른 트랙이 넓이 트랙과 같고 이은 프레임도 없어서, 검출기를 COCO YOLOX로 바꾼 것만으로 맞는 사람이 잡혔다. RHvPB8NLPsg와 fxLBRXaq0Vs는 MediaPipe 겹침으로 넓이와 다른 트랙을 골랐다. 0KcjUUnD7Fg와 rERjXT_2xTo는 고른 트랙은 같고 빈 구간을 다른 트랙으로 이었다. 다만 발차기 영상에는 COCO 검출기에 넓이 규칙만 쓴 (b)를 돌리지 않았으므로, 검출기 효과와 잇기 효과를 영상마다 나눠서 재지는 못했다.

### 고쳐지지 않은 영상: RlxAAeqyAmA_38-52 (21.3%)
- 어긋난 프레임은 231~307번(MediaPipe 프레임 번호, 이 영상은 원본 프레임과 같다)이다. 프레임을 그려 확인했다.
- 원인은 MediaPipe 쪽이다. 발차기하는 사람이 착지한 직후(약 230번)부터 MediaPipe가 오른쪽에서 미트를 들고 서 있는 사람들 쪽으로 옮겨 갔다. 231~306번에서 GEM-X는 고른 트랙(트랙 0)으로 발차기한 사람을 계속 따라갔으므로, 이 구간의 어긋남은 GEM-X가 아니라 MediaPipe가 틀린 것이다.
- 트랙 0은 306번에서 끝나고, 잇기 규칙이 307~419번을 트랙 7로 이었다(겹침 비율 0.836). 그런데 트랙 7은 미트를 든 사람들이다. MediaPipe가 이미 그쪽을 잡고 있어서 겹침 비율이 높게 나왔다. 그래서 307번 이후는 MediaPipe와 GEM-X가 같은 (틀린) 사람을 잡아 s24로는 어긋남이 아니지만, 발차기한 사람은 아니다.
- 고르기와 잇기가 MediaPipe를 기준으로 삼기 때문에, MediaPipe가 사람을 바꾸면 따라 바뀐다. s24도 MediaPipe와의 일치만 재므로 둘이 함께 틀린 구간은 드러나지 않는다. 다른 영상에서도 이런 구간이 있을 수 있지만 31개를 모두 눈으로 확인하지는 않았다.

### AIST++ 30시퀀스 (회귀 확인)

| 방법 | MPJPE (mm) | PA-MPJPE (mm) |
|---|---|---|
| (a) 기존 (HumanArt, 넓이) | 62.65 | 39.99 |
| (b) COCO YOLOX, 넓이 | 62.34 | 38.89 |
| (c) COCO YOLOX + 고르기 + 잇기 | 62.34 | 38.89 |

- (b) − (a): MPJPE −0.31 [−0.86, +0.26], PA-MPJPE −1.10 [−1.59, −0.63]. R2(상한 +1mm 이하)를 만족했다. 검출기를 COCO YOLOX로 바꿔도 정확도는 유지됐고 PA-MPJPE는 조금 좋아졌다.
- (c) − (a): (b) − (a)와 같다. R1을 만족했다.
- (c) − (b): 0.00mm. AIST++는 한 사람만 나와서 30시퀀스 모두 고른 트랙이 넓이 트랙과 같았고 이은 프레임도 없었다. 그래서 이 데이터로는 고르기·잇기의 정확도 영향을 볼 수 없고, 사람이 하나일 때 아무것도 바꾸지 않는다는 것만 확인됐다.

### 처리 시간과 환경
- GPU는 NVIDIA GeForce RTX 5090(드라이버 610.88), GEM-X 환경은 Python 3.11.9, torch 2.11.0+cu128, onnxruntime 1.32.0(CPU), numpy 2.4.6, OpenCV 4.14.0이다. 평가 환경(.venv)은 Python 3.11.9, numpy 1.26.4이다.
- s60 검출·추적(CPU, onnxruntime): AIST++ 10,434프레임에 0.73 s/프레임, 발차기 37,728프레임에 0.26 s/프레임. AIST++ 쪽은 추가 확인 실행과 CPU를 나눠 써서 느렸다.
- GEM-X(상자 넣기): AIST++ (b) 0.099 s/프레임, (c) 0.121 s/프레임, 발차기 0.051 s/프레임. 기존 설정 (a)는 검출이 안에 들어 있어 AIST++에서 0.246 s/프레임이었다. 피크 VRAM은 모두 4.3GB였다.
- 고르기를 붙인 경로 전체(검출 + GEM-X)는 CPU 검출 때문에 기존보다 느리다. 검출을 GPU onnxruntime으로 돌리면 줄어들 것으로 보지만 이번에는 시험하지 않았다.

### 쓴 부품의 라이선스
- 검출기: Megvii YOLOX-X COCO 가중치(`yolox_x.onnx`, YOLOX 0.1.1rc0 배포본), Apache-2.0. 저장소에는 넣지 않았다.
- 추적기: GEM-X에 들어 있는 ByteTracker(`gem/common/detectors/bytetrack.py`, MIT), 상자 다듬기(`smooth_boxes`, `square_crops`)와 영상 정규화는 GEM-X 코드(Apache-2.0)를 불러 썼다.
- 고르기·잇기(`scripts/s60_person_track.py`)는 이번에 새로 짰고 MIT로 공개한다. `colab/gvhmr_batch.py`(GVHMR 파생, 비상업)의 코드는 복사하지 않았다. ultralytics는 쓰지 않았다.

### 저장한 것
- 저장소에 넣은 것: 상자 `data/gemx_boxes/{aist_sel,aist_coco,sel}`(npz와 `person_track.csv`), AIST++ GEM-X 출력 `data/gemx_out/{aist_coco,aist_sel}`, 발차기 33관절 좌표 `data/{raw,test,test2}_keypoints_gemx_sel`, 결과 `results/capture/gemx_select.md`, `.json`, `results/gemx_track_mismatch_sel.csv`.
- 발차기 GEM-X 원본 출력(`data/gemx_out/sel`, `data/gemx_out/recheck`)은 기존 `_gemx`와 같게 저장소에 넣지 않았다. 상자와 `gemx_batch.py --boxes-from`으로 다시 만들 수 있다.

### 사후: 분류기 30번 비교 (결과를 본 뒤)
- `s2_build_dataset.py --source gemx_sel`로 `data/dataset_gemx_sel`을 만들었다(train 1458, val 103, test 355 윈도우). `y_*`, `g_*`, `videos.json`은 `data/dataset`과 같았다. X는 모든 윈도우에서 조금씩 달랐다(평균 절대 차이 train 0.012, test 0.049). 검출기가 바뀌어 고친 영상이 아닌 곳도 상자가 조금씩 달라졌기 때문이다.
- 환경 확인으로 기존 E_H1 설정을 그대로 다시 돌렸다(태그 `E2_0_check_E_H1`, `dataset_gemx`는 저장소의 `_gemx` 좌표로 다시 만들었다). 30번 모두 E_H1_mlp_gemx와 같은 숫자였다. 그래서 기존 E 결과를 그대로 기준으로 썼다.
- `s6_cv.py --device cuda --deterministic --fold-repeats 3 --seeds 42 ... 51 --kick-from dataset --save-preds`로 E2_H1(mlp), E2_H2(cnn), E2_H3(cnn + Kimodo 합성)을 돌리고 `s20_seed_compare.py --out E2_compare`로 짝 비교했다(`results/cv/E2_compare.md`).

| 기준 → 바꾼 것 | 기준 | 고르기 | 짝 차이 평균 | 오른 횟수 | 95% 구간 |
|---|---|---|---|---|---|
| E_H1_mlp_gemx → E2_H1_mlp_gemx_sel | 0.437 ± 0.038 | 0.433 ± 0.032 | −0.004 | 16/30 | [−0.018, +0.010] |
| E_H2_cnn_gemx → E2_H2_cnn_gemx_sel | 0.453 ± 0.044 | 0.454 ± 0.039 | +0.001 | 15/30 | [−0.012, +0.013] |
| E_H3_cnn_gemx_synth → E2_H3_cnn_gemx_sel_synth | 0.453 ± 0.053 | 0.441 ± 0.051 | −0.012 | 11/30 | [−0.022, −0.002] |

- H1과 H2는 차이를 확인하지 못했다. H3는 구간 전체가 0 아래라 고른 좌표 쪽이 조금 낮았다(−0.012). 사람을 바로잡아도 분류 정확도는 오르지 않았다.
- 이 비교의 입력 차이에는 고르기·잇기 효과만 있는 것이 아니다. 31개 영상이 모두 새로 받은 파일이고(추가 확인에서 7개는 같은 결과를 냈지만 나머지는 확인하지 않았다), 검출기도 HumanArt에서 COCO YOLOX로 바뀌었다. 그래서 이 차이를 고르기 효과로만 읽을 수는 없다.
- 최종 모델은 바꾸지 않았다.

### 정리
- 받은 영상(`data/source_videos`, `data/raw_videos`, `data/test_videos`, `data/test2_videos`, `data/gt_aist/videos_views/c01`), COCO 검출기 가중치, 임시 폴더를 지웠다. 영상은 저장소에 올리지 않았다.
