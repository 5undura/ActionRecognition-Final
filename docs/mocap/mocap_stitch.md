# U: 끊긴 트랙 이어 붙이기 (GVHMR 사람 상자)

> 12/9 이전의 기록이다. 여기 나오는 발차기 영상 수(31·34개 등)와 분류기 숫자는 태권도 영상만으로 데이터셋을 바꾸기 전 것이다. 새 데이터(32영상) 숫자는 `docs/report_draft.md`에 있다. AIST++·MADS처럼 정답이 있는 데이터의 숫자는 데이터셋 변경과 관계없다.

이 문서에만 기록한다. `report_draft.md`, `experiment_log.md`, `mocap_extension.md`는 고치지 않는다.

## 계획 (실행 전에 적음, 2026-12-04)

### 배경
실험 T(`docs/mocap/track_select.md`)에서 트랙을 고르는 규칙 (a)를 적용한 뒤에도 세 영상은 GVHMR과 MediaPipe가 화면에서 다른 곳을 보는 프레임이 많이 남았다. 지금 저장소의 `data/*_keypoints_hmr`로 `scripts/s24_track_mismatch.py`를 돌린 어긋난 프레임 비율(엉덩이 중심 거리가 몸길이의 0.5배를 넘는 프레임)은 다음과 같다.

| 영상 | 나눔 | 어긋난 프레임 | 어긋난 구간 (T에서 본 것) |
|---|---|---|---|
| rERjXT_2xTo_54-79.0 | 학습 (돌려차기) | 25% | 34~105, 353~425, 592~629 |
| RlxAAeqyAmA_38-52.0 | 학습 (돌개차기) | 52% | 231~419 |
| RHvPB8NLPsg_8-17.0 | test (돌개차기) | 16% | 228~269 |

T에서 본 원인은 트랙 선택이 아니라 트랙이 끊기는 것이었다. YOLO 추적이 같은 사람을 중간에 놓쳤다가 새 번호로 다시 잡으면, GVHMR 데모는 고른 트랙 하나만 쓰고 그 트랙이 없는 프레임은 상자를 보간하거나(가운데 구간) 마지막 상자를 그대로 늘린다(앞뒤 끝). 그 구간에서 GVHMR은 사람이 없는 곳을 본다.

### 가설
고른 트랙이 없는 구간에는 같은 사람이 다른 번호의 트랙으로 잡혀 있다. 이 트랙을 이어 붙이면 세 영상의 어긋난 프레임 비율이 10% 아래로 내려간다.

### 바꾸는 것 (한 가지): `colab/gvhmr_batch.py --stitch`
`--select`로 고른 트랙(규칙 (a), T와 같음)이 없는 프레임 구간(빈 구간)마다 다음을 한다.

1. 후보: 그 빈 구간에 한 프레임 이상 나오고, 고른 트랙과 같은 프레임에 한 번도 같이 나오지 않는 트랙. 같은 프레임에 같이 나오는 트랙은 다른 사람이므로 뺀다.
2. 점수: 후보가 빈 구간에 나온 프레임에서만 기존 `mp_overlap`(MediaPipe 몸 12관절이 상자를 가로세로 10% 넓힌 것 안에 든 비율의 합)을 계산한다. 겹침 비율 = 점수 ÷ 후보가 빈 구간에 나온 프레임 수. MediaPipe가 사람을 못 잡은 프레임은 0으로 센다(T와 같음).
3. 점수가 가장 높은 후보의 겹침 비율이 0.5 이상이면 그 후보의 상자를 그 프레임들에 쓴다. 빈 구간에 채우지 못한 프레임이 남으면 남은 후보로 2~3을 되풀이한다.
4. 후보가 없거나 가장 높은 후보의 겹침 비율이 0.5 미만이면 남은 프레임은 지금처럼 보간한다(데모와 같은 선형 보간, 앞뒤 끝은 가장 가까운 값). 이어 붙인 상자 전체는 데모와 같은 이동 평균(5프레임 두 번)으로 다듬는다.
5. 실제 상자(고른 트랙이나 이어 붙인 트랙)가 있는 프레임은 npz의 `measured` 배열에 True, 보간한 프레임은 False로 남긴다. 로그 `track_select.csv`에 stitch 열(빈 구간, 쓴 트랙과 프레임 수와 비율, 버린 후보와 비율, 보간 프레임 수)을 붙인다.

`--stitch`를 주지 않으면 코드 경로가 전과 같다. 확인 방법은 아래 "동일성 확인"에 적었다.

같이 바꾸는 도구: `scripts/s18_hmr_to_mediapipe.py`에 `--out-suffix`(기본 `_hmr`, 지금과 같음)를 추가해 기존 폴더를 덮어쓰지 않고 `data/*_keypoints_hmr_v3`에 저장한다. GVHMR npz에 `measured`가 있으면 변환한 npz에도 `frames`와 같은 순서로 옮긴다. 둘 다 옵션이 없을 때의 동작은 바뀌지 않는다.

### 절차
1. 동일성 확인: `--stitch` 없이 `--select --select-only`로 세 대상 영상의 고르기 로그를 다시 만들어 `results/track_select/track_select.csv`의 같은 줄과 트랙 번호(area, mp, legs, chosen)와 점수가 같은지 본다. 그리고 `--stitch` 없이 RHvPB8NLPsg_8-17.0의 GVHMR을 다시 돌려(`--select`, T와 같은 설정) s18로 변환한 결과가 지금의 `data/test_keypoints_hmr` 파일과 같은지(관절 위치 차이 mm) 본다. T 때 이 PC에서 돌린 결과와의 차이이므로 0이거나 GPU 연산 차이 수준이어야 한다.
2. 고르기 로그: `--select --select-only --stitch`로 34개 영상(학습·검증 22, test 9, test2 3, 제외 영상 포함. 드라이브의 목록에서 빠진 Bp_QVO7kYtg_45-56은 `--skip`) 전체의 로그를 `results/track_select/track_select_stitch.csv`로 만든다. 바뀌는 영상 = 다른 트랙을 한 프레임이라도 이어 붙인 영상. 그 수와 목록, 영상마다 보간으로 남은 프레임 수를 기록한다.
3. 바뀐 영상만 GVHMR을 다시 돌린다(`--select --stitch --changed-only`, 결과는 저장소 밖의 새 폴더). s18로 변환해 `data/*_keypoints_hmr_v3`에 저장한다. 바뀌지 않은 영상은 지금 `data/*_keypoints_hmr`의 파일을 그대로 복사해 v3 폴더가 34개 전부를 갖게 한다(전후 표를 같은 34개로 만들기 위해). 기존 `_hmr`, `_hmr_v1` 폴더는 건드리지 않는다.
4. 표: s24를 `--hmr-suffix _hmr`(전)과 `_hmr_v3`(후)로 돌려 `results/track_select/mismatch_v3.csv`를 만들고, 바뀐 영상의 전후 어긋난 비율, s18의 축 상관과 평균 거리, `measured=False` 프레임 수를 `results/track_select/stitch.md`에 적는다.

### 지표와 판단 기준
- 주 지표: 세 대상 영상의 s24 어긋난 프레임 비율. 목표는 세 영상 모두 10% 아래.
  - 세 영상 모두 10% 아래면 가설이 맞다고 본다.
  - 일부만 내려가면, 내려가지 않은 영상의 남은 어긋난 프레임이 `measured=False`(이어 붙일 트랙이 없거나 비율 0.5 미만) 구간에 있는지 본다. 그 구간이면 "차는 사람이 어떤 트랙에도 없는 구간"으로 실패를 그대로 적고, 아니면 다른 원인으로 따로 적는다.
- 보조 지표: s18이 계산하는 MediaPipe 대비 축 상관(x, y, z)과 평균 거리(mm), 바뀐 다른 영상의 어긋난 비율. 대상이 아닌 영상의 어긋난 비율이 늘어나면(5%p 넘게) 이어 붙이기가 다른 사람을 붙인 것으로 보고 그대로 적는다.
- 제외 영상(VGdFB19ILq8_0-10.0)은 표에 넣지만 판단에는 쓰지 않는다.

### 미리 예상
- rERjXT_2xTo는 T에서 차는 사람이 트랙 3, 5, 7 등으로 끊겨 잡힌 것을 봤으므로 가장 크게 좋아질 것이다.
- RlxAAeqyAmA(뒷부분 231~419)와 RHvPB8NLPsg(228~269)는 고른 트랙이 끝난 뒤 같은 사람이 새 트랙으로 잡혔는지 모른다. YOLO가 차는 사람을 아예 놓친 구간이면 이어 붙일 후보가 없어서 그대로 남는다.
- 사람이 한 명만 나오는 영상은 빈 구간에 후보가 없어서 바뀌지 않는다. 바뀌는 영상은 대상 세 개를 포함해 5개 안쪽일 것이다.

### 하지 않는 것과 멈춤 규칙
- 분류기 재학습, 최종 모델, test/test2 평가는 하지 않는다. `data/dataset_hmr`도 다시 만들지 않는다.
- 규칙의 숫자(0.5, 상자 넓힘 10%, 후보 조건)는 결과를 보고 바꾸지 않는다. 바꿔야 할 이유가 생기면 바꾸지 않은 결과를 먼저 적고 따로 적는다.
- 원본 영상, SMPL/SMPL-X 파일, 모델 가중치는 커밋하지 않는다. 작업이 끝나면 영상, SMPL 파일, 임시 폴더를 지운다.

## 결과 (2026-12-04)

### 실행 환경과 시간
- GPU: NVIDIA GeForce RTX 5090 (드라이버 610.88), Windows 11.
- GVHMR 환경: Python 3.10.22, torch 2.7.1+cu128 (CUDA 12.8), numpy 1.23.5, ultralytics 8.2.42, pytorch3d 0.7.9, GVHMR 커밋 ee960bb. 체크포인트(gvhmr, vitpose, yolo) sha256은 `gvhmr_ckpts/sums.txt`와 같았다. torch 2.6 이후 `torch.load`의 기본값이 바뀌어 YOLO 가중치를 못 읽어서, 지난번처럼 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`을 주고 돌렸다.
- 영상과 SMPL 파일: 드라이브 `MoCap/videos`를 zip으로 받았다(35개, 크기가 드라이브와 같음). SMPL은 `MoCap/SMPL`에서 SMPLX_NEUTRAL.npz와 basicmodel_neutral(SMPL_NEUTRAL.pkl)만 받았다.
- 시간: 동일성 확인용 고르기(3개) 205초, 34개 고르기(`--select-only --stitch`) 2806초, GVHMR 재실행은 동일성 확인 1개 73초와 이어 붙인 9개 1426초(영상당 81~489초, 0KcjUUnD7Fg 2698프레임이 가장 오래 걸림). 전체 GVHMR 단계 1718초.

### 동일성 확인
- `--stitch` 없이 만든 세 대상 영상의 고르기 로그는 `results/track_select/track_select.csv`의 같은 줄과 트랙 수, area·mp·legs·chosen, 트랙별 점수까지 모두 같았다. `--stitch`를 준 34개 로그도 stitch 열을 빼면 34줄 모두 같았다(`track_select_nostitch_check.csv`, `track_select_stitch.csv`).
- `--stitch` 없이 RHvPB8NLPsg_8-17.0의 GVHMR을 이 PC에서 다시 돌려 s18로 변환한 결과는 지금의 `data/test_keypoints_hmr` 파일과 관절 좌표 차이 0mm, 화면 좌표 차이 0픽셀로 같았다. 옵션을 주지 않으면 결과가 전과 같다.

### 고르기 로그 (`results/track_select/track_select_stitch.csv`)
- 다른 트랙을 한 프레임이라도 이어 붙인 영상은 34개 중 9개였다. 예상(5개 안쪽)보다 많았다. 학습 5개(aWjz5NgzhTw, PrAARwust9M, rERjXT_2xTo, oU3yIVx0qK0, RlxAAeqyAmA), test 2개(0KcjUUnD7Fg, l8m06qzbQPo), test2 2개(qSnCZkCyn4A, fxLBRXaq0Vs)다. 나머지 25개는 빈 구간이 없거나 후보가 없어서 바뀌지 않았다.
- 겹침 비율 0.5 미만으로 후보를 버린 경우는 3개였다. RlxAAeqyAmA 트랙 7(0.00), 0KcjUUnD7Fg 트랙 2(0.00), b0kc_Xu7qQQ 트랙 1(0.48)이다. b0kc_Xu7qQQ는 그래서 바뀌지 않았다.
- 예상과 다른 점: RHvPB8NLPsg는 빈 구간이 2개, 모두 4프레임뿐이라 이어 붙일 것이 없었다. T에서는 이 영상의 남은 어긋남이 트랙이 끝난 뒤 상자를 늘린 탓이라고 적었는데, 고른 트랙 1은 영상 끝까지 있었다(아래 실패 분석).

### 대상 세 영상 (`results/track_select/stitch.md`)

| 영상 | 어긋난 프레임 전 → 후 | 축 상관 x / y / z 전 → 후 | 평균 거리 전 → 후 | 이어 붙인 트랙 | 보간 프레임 |
|---|---|---|---|---|---|
| rERjXT_2xTo_54-79.0 | 24.6% → 1.1% | 0.77 / 0.93 / 0.48 → 0.84 / 0.96 / 0.60 | 180 → 144mm | 2, 1, 5, 7, 4, 6 (498프레임) | 6 |
| RlxAAeqyAmA_38-52.0 | 51.9% → 25.4% | 0.59 / 0.83 / 0.51 → 0.76 / 0.92 / 0.67 | 299 → 235mm | 8 (83프레임) | 92 |
| RHvPB8NLPsg_8-17.0 | 15.6% → 15.6% | 그대로 0.81 / 0.93 / 0.55 | 195mm 그대로 | 없음 | 4 |

- 목표(세 영상 모두 10% 아래)는 rERjXT_2xTo만 넘었다. 가설은 rERjXT_2xTo에서만 맞았다. 이 영상은 T에서 본 대로 차는 사람이 트랙 여러 개로 끊겨 잡혔고, 이어 붙인 뒤 남은 어긋난 프레임 8개는 트랙이 바뀌는 경계(105, 351, 423~425, 627~629프레임)에 있었다.
- RlxAAeqyAmA는 52%에서 25%로 줄었지만 10% 아래로 내려가지 않았다. RHvPB8NLPsg는 바뀌지 않았다.

### 실패 분석
계획에서는 남은 어긋난 프레임이 보간 구간(measured=False)에 있으면 "차는 사람이 어떤 트랙에도 없는 구간"으로 보기로 했다. 두 영상은 그렇지 않았다. 남은 어긋난 프레임 중 보간 프레임은 RlxAAeqyAmA 93개 중 16개, RHvPB8NLPsg 42개 중 1개였다. 나머지는 실제 상자가 있는 프레임이었다.

- 남은 구간은 RlxAAeqyAmA 231~322프레임, RHvPB8NLPsg 228~269프레임이다. 두 영상 모두 이 구간 바로 앞 한 프레임에서 MediaPipe가 사람을 놓쳤다(230, 227프레임). 그다음 프레임부터 MediaPipe 엉덩이가 화면에서 250픽셀(RlxAAeqyAmA), 500픽셀(RHvPB8NLPsg) 떨어진 곳으로 옮겨 갔다. GVHMR 상자와 엉덩이는 그 사이 끊기지 않고 이어졌다. 구간 앞 60프레임에서는 MediaPipe 엉덩이의 98%가 GVHMR 상자 안에 있었고, 구간 안에서는 0%였다.
- 영상 프레임에 두 방법의 관절을 그려서 봤다(220~280프레임). 두 영상 모두 GVHMR은 착지한 뒤의 차는 사람을 계속 잡고 있었고, MediaPipe는 미트를 들고 있는 사람에게 옮겨 가 있었다. 남은 어긋남은 GVHMR이 사람을 잘못 잡은 것이 아니라 MediaPipe가 사람을 바꿔 잡은 것이다. s24 지표는 MediaPipe를 기준으로 두기 때문에 이런 프레임도 어긋남으로 센다.
- 그래서 이 두 영상은 이어 붙이기로 고칠 수 없다. "차는 사람이 어떤 트랙에도 없는 구간" 때문에 생긴 실패는 세 대상 영상에서는 없었다. 그런 구간이 실제로 있었던 곳은 RlxAAeqyAmA의 앞부분(0~52프레임, 고른 트랙이 53프레임부터 시작하고 이어 붙일 후보가 없음)과 이어 붙인 뒤 남은 짧은 보간 구간들(307~328프레임 등)이다. 이 프레임들은 거의 어긋나지 않았다(보간 92프레임 중 어긋남 16프레임).
- T 문서에서 RHvPB8NLPsg의 남은 어긋남을 "트랙이 끝난 뒤 마지막 상자를 이어 붙였기 때문"이라고 적은 것은 이번 확인으로 보면 맞지 않았다. RlxAAeqyAmA도 231~306프레임은 고른 트랙이 실제로 있는 구간이었다. T 문서는 고치지 않고 여기에만 적는다.

### 대상이 아닌 영상
- 이어 붙인 나머지 6개 영상은 어긋난 비율이 모두 줄거나 그대로였다. aWjz5NgzhTw 6.0% → 0.9%, PrAARwust9M 5.5% → 0.0%, fxLBRXaq0Vs 5.0% → 0.9%, 0KcjUUnD7Fg 1.7% → 0.2%, qSnCZkCyn4A 0.7% → 0.0%, oU3yIVx0qK0와 l8m06qzbQPo는 0% 그대로였다. 평균 거리도 모두 줄거나 같았다(fxLBRXaq0Vs 238 → 142mm가 가장 큼). 5%p 넘게 늘어난 영상은 없어서, 이어 붙이기가 다른 사람을 붙인 경우는 이 지표로는 보이지 않았다.
- oU3yIVx0qK0는 이어 붙인 뒤에도 보간이 363프레임 남았다. MediaPipe도 이 영상의 360프레임에서 사람을 못 잡았으므로 사람이 화면에 없거나 가려진 구간으로 보인다(확인하지 않음).
- 제외 영상 VGdFB19ILq8은 빈 구간 17개(167프레임)에 쓸 수 있는 후보가 없어서 바뀌지 않았다(판단에 쓰지 않음).
- 제외 영상을 뺀 33개 평균 어긋난 비율은 3.4% → 1.4%, 10%를 넘는 영상은 3개 → 2개(RlxAAeqyAmA, RHvPB8NLPsg)였다.

### 데이터
- `data/*_keypoints_hmr_v3`: 34개. 이어 붙인 9개는 새로 변환한 것이고(npz에 `measured` 포함), 나머지 25개는 `data/*_keypoints_hmr`(T)의 파일을 그대로 복사했다. 기존 `_hmr`, `_hmr_v1` 폴더는 건드리지 않았다.
- 분류기 재학습, `dataset_hmr` 재생성, test/test2 평가는 하지 않았다. 학습 영상 5개의 GVHMR 좌표가 바뀌었으므로 분류 비교를 하려면 따로 계획을 세워야 한다.

### 바뀐 파일
- `colab/gvhmr_batch.py`: `--stitch` 추가. `--select`와 같이 줄 때만 동작한다.
- `scripts/s18_hmr_to_mediapipe.py`: `--out-suffix` 추가(기본 `_hmr`), GVHMR npz에 `measured`가 있으면 옮김.
- `scripts/s30_stitch_table.py`: 전후 표.
- `results/track_select/`: `track_select_stitch.csv`(34개 고르기 로그), `track_select_nostitch_check.csv`(동일성 확인), `track_select_stitch_rerun.csv`, `gvhmr_stitch_log.csv`(재실행 9개), `mismatch_v3.csv`(s24), `stitch.md`, `stitch.csv`(영상별 전후 숫자).
