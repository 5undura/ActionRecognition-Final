# G: 그래프 합성곱(ST-GCN)과 작은 Transformer 비교

> 12/9 이전의 기록이다. 여기 나오는 발차기 영상 수(31·34개 등)와 분류기 숫자는 태권도 영상만으로 데이터셋을 바꾸기 전 것이다. 새 데이터(32영상) 숫자는 `docs/report_draft.md`에 있다. AIST++·MADS처럼 정답이 있는 데이터의 숫자는 데이터셋 변경과 관계없다.

이 문서에만 기록한다. `report_draft.md`, `README.md`, `progress.md`, `experiment_log.md`, `process.md`, 기존 `mocap_*.md`는 고치지 않는다. 다른 PC가 쓰는 `scripts/s40_*`와 `docs/mocap/mocap_views.md`는 건드리지 않는다. 최종 모델과 test/test2 평가는 바꾸지 않는다.

## 계획 (실행 전에 적음, 2026-12-05)

### 왜 하는가
지금까지 비교한 분류 모델은 MLP, LSTM, 1D-CNN이다. 관절 데이터에서 많이 쓰는 모델은 관절 연결을 그래프로 보는 그래프 합성곱(ST-GCN 계열)과, 프레임 사이 관계를 주의(attention)로 보는 Transformer다. 이 두 모델을 지금까지와 같은 조건으로 돌려 1D-CNN보다 나은지 확인한다.

### 가설
ST-GCN은 관절 연결 구조를 미리 알고 있어서, 같은 파라미터 수의 1D-CNN보다 발차기 윈도우 balanced accuracy가 높다. 작은 Transformer는 학습 데이터(약 1500윈도우)가 적어서 1D-CNN보다 낫지 않을 것이다.

### 모델 (`scripts/models.py`에 추가, 기존 모델은 그대로)
- STGCN(`ActionSTGCN`): 입력 (배치, 30, 99)를 (배치, 3, 30프레임, 33관절)로 바꾼다. 인접 행렬은 MediaPipe 공식 뼈 연결 35개로 만들고, 공식 연결에서는 얼굴(0~10)이 몸과 떨어져 있어서 입 양끝(9, 10)을 같은 쪽 어깨(11, 12)에 이었다. ST-GCN 원 논문(Yan et al., 2018)의 거리 분할(자기 자신, 이웃 관절 2갈래)과 정규화 D^-1/2 A D^-1/2를 쓰고, 연결마다 곱하는 가중치(edge importance)도 학습한다. 블록은 원 논문과 같이 공간 그래프 합성곱 → BN → ReLU → 시간 합성곱(커널 9) → BN → 잔차 → ReLU이다. 입력 BN(관절·축마다) → 블록 → 시간·관절 평균 풀링 → Linear. 채널이 늘어나는 블록에서는 시간축을 반으로 줄인다(원 논문 방식).
  - stgcn_s: 블록 3개, 채널 (32, 32, 48), 파라미터 53,823개
  - stgcn_l: 블록 4개, 채널 (64, 96, 128, 128), 파라미터 516,049개
- 작은 Transformer(`ActionTransformer`): 프레임마다 99개 숫자를 Linear로 d차원 임베딩 → 사인 위치 인코딩 → 인코더 층(자기 주의 + 피드포워드, 층 정규화 먼저) → 층 정규화 → 프레임 평균 풀링 → Linear. 드롭아웃은 PyTorch 인코더 기본값 0.1을 그대로 둔다.
  - transformer_s: d=48, 2층, 헤드 4, 피드포워드 128, 파라미터 49,171개
  - transformer_l: d=128, 4층, 헤드 4, 피드포워드 256, 파라미터 543,363개
- 비교 기준 1D-CNN은 52,483개다. s는 이와 비슷하게, l은 약 10배로 맞췄다. 크기는 파라미터 수만 보고 정했고 결과를 보고 바꾸지 않는다.
- 학습 설정은 1D-CNN과 같다: epoch 10, 학습률 1e-3, Adam, 배치 16, 손실 CrossEntropy, 가중치 감쇠 없음. 바꾸지 않는다.

### 코드 변경 (기본 동작은 그대로)
- `scripts/s6_cv.py`: `--model`에 `stgcn`, `transformer`를 추가하고, 크기를 고르는 `--model-size`(s 또는 l, 기본 s)를 추가했다. 기존 모델은 지금처럼 `build_model`로 만든다.
- 확인: 바꾼 s6으로 1D-CNN(시드 42, 겹 배정 3, 3번)을 다시 돌린 결과가 E0_S_R7_cnn의 같은 3번과 모든 숫자가 같았다. 새 모델 두 개(l, epoch 1, 3번)를 두 번 돌린 결과도 서로 모든 숫자가 같았다(결정적 실행 확인). 이 확인 실행의 점수는 판단에 쓰지 않는다.

### 비교 방식 (S·E와 같음)
- 환경: `C:\3DMoCap\cls_env`(Python 3.12.10, torch 2.11.0+cu128), GPU NVIDIA GeForce RTX 5090. E에서 같은 PC로 다시 돌린 E0_ 기준을 쓴다.
- GPU 결정적 실행(`--device cuda --deterministic`), 시드 42~51 × 겹 배정 3 = 30번(`--fold-repeats 3 --seeds 42 ... 51`), `--save-preds`.
- 지표: 발차기 윈도우 balanced accuracy. 같은 겹 배정·시드끼리 30쌍의 짝 차이 평균, 오른 횟수, 부트스트랩 95% 구간(`scripts/s20_seed_compare.py`).
- 태그
  - G_stgcn_s: `--model stgcn --model-size s`
  - G_stgcn_l: `--model stgcn --model-size l`
  - G_tf_s: `--model transformer --model-size s`
  - G_tf_l: `--model transformer --model-size l`
  - G_stgcn_synth: `--model stgcn --model-size l --synth synth_keypoints`
  - G_tf_synth: `--model transformer --model-size l --synth synth_keypoints`
- 입력은 모두 MediaPipe 좌표(`dataset`)다. 합성은 크기 l로만 돌린다(요청대로 "가장 큰 쪽").
- 짝 비교(`--out G_compare`)
  - E0_S_R7_cnn(1D-CNN) → G_stgcn_s, G_stgcn_l, G_tf_s, G_tf_l
  - E0_S_K1_synth(1D-CNN + Kimodo 합성) → G_stgcn_synth, G_tf_synth

### 판단 기준
- 설정마다 따로 판단한다. 95% 구간 전체가 0 위이면 "1D-CNN보다 낫다", 0을 지나면 "차이를 확인하지 못했다", 전체가 0 아래이면 "1D-CNN보다 나쁘다".
- 채택 기준(참고용): 짝 차이 평균이 +0.05 이상이고 두 설정의 표준편차보다 클 것. 넘어도 최종 모델은 바꾸지 않는다.
- ST-GCN 가설은 stgcn_s 또는 stgcn_l 중 하나라도 1D-CNN 대비 구간이 0 위이면 맞았다고 본다. Transformer는 같이 적는다.

### 사후 (계획에 사후로 표시)
- 입력 좌표와 모델 구조 중 무엇이 더 중요한지 보려고, MediaPipe 입력에서 평균이 더 높은 ST-GCN 크기 하나(G_stgcn_s와 G_stgcn_l 중)를 GVHMR 좌표(`dataset_hmr`, `--kick-from dataset`)로 돌린다. 태그 G_stgcn_hmr_post.
- 짝 비교(`--out G_compare_post`): E0_T_H2_cnn_hmr(1D-CNN, GVHMR) → G_stgcn_hmr_post (GVHMR 입력에서 구조 효과), 고른 G_stgcn_x → G_stgcn_hmr_post (ST-GCN에서 입력 효과). 본 비교의 E0_S_R7_cnn → E0_T_H2_cnn_hmr(1D-CNN에서 입력 효과)도 같이 낸다.
- 사후 결과는 참고로만 쓴다.

### 기록할 것
- 파라미터 수, 학습 시간(s6이 json에 남김), 클래스별 재현율(s20 표), GPU 이름, torch 버전.

### 멈춤 규칙
- 모델 구조, 크기, 학습 설정, 판단 기준은 결과를 보고 바꾸지 않는다. 설정마다 한 번만 돌린다.
- test 8영상과 test2는 보지 않는다(s6은 교차검증만 한다).

## 결과

### 본 비교 (MediaPipe 입력)
- 6개 설정을 계획대로 30번씩 돌렸다. GPU NVIDIA GeForce RTX 5090, torch 2.11.0+cu128, 결정적 실행. 표 전체는 `results/cv/G_compare.md`에 있다.
- 지표는 발차기 윈도우 balanced accuracy이고, 짝 차이는 같은 겹 배정·시드끼리 30쌍의 차이다.

| 기준 → 바꾼 것 | 파라미터 수 | 학습 시간(30번) | 기준 평균 | 바꾼 것 평균 | 짝 차이 평균 | 오른 횟수 | 95% 구간 | 판단 |
|---|---|---|---|---|---|---|---|---|
| E0_S_R7_cnn → G_stgcn_s | 53,823 | 631초 | 0.414 | 0.373 | -0.041 | 9/30 | [-0.064, -0.018] | 1D-CNN보다 나쁘다 |
| E0_S_R7_cnn → G_stgcn_l | 516,049 | 810초 | 0.414 | 0.386 | -0.028 | 14/30 | [-0.053, -0.004] | 1D-CNN보다 나쁘다 |
| E0_S_R7_cnn → G_tf_s | 49,171 | 668초 | 0.414 | 0.363 | -0.051 | 7/30 | [-0.069, -0.032] | 1D-CNN보다 나쁘다 |
| E0_S_R7_cnn → G_tf_l | 543,363 | 1177초 | 0.414 | 0.383 | -0.031 | 7/30 | [-0.050, -0.011] | 1D-CNN보다 나쁘다 |
| E0_S_K1_synth → G_stgcn_synth | 516,049 | 1618초 | 0.440 | 0.398 | -0.043 | 9/30 | [-0.064, -0.022] | 1D-CNN보다 나쁘다 |
| E0_S_K1_synth → G_tf_synth | 543,363 | 2552초 | 0.440 | 0.389 | -0.051 | 5/30 | [-0.069, -0.034] | 1D-CNN보다 나쁘다 |

(1D-CNN은 파라미터 52,483개, 학습 시간 E0_S_R7_cnn 323초, E0_S_K1_synth 584초)

- 가설은 맞지 않았다. ST-GCN은 두 크기 모두 1D-CNN보다 구간 전체가 0 아래였다. Transformer도 예상대로 1D-CNN보다 낮았다. 6개 모두 채택 기준을 넘지 못했고 최종 모델은 바꾸지 않았다.
- 두 모델 모두 큰 쪽(l)이 작은 쪽(s)보다 평균이 0.013~0.020 높았지만 1D-CNN에는 못 미쳤다. Kimodo 합성을 넣으면 두 모델 모두 0.006~0.012 올랐는데, 1D-CNN에서 오른 폭(+0.026)보다 작았다.
- 클래스별로 보면 떨어진 것은 주로 앞차기였다. 앞차기 재현율이 1D-CNN 0.30에서 ST-GCN 0.19~0.23, Transformer 0.16~0.17로 내려갔고, 돌려차기(0.32~0.38)와 돌개차기차기(0.58~0.60)는 1D-CNN(0.34, 0.60)과 비슷했다.
- 표준편차는 1D-CNN(0.067)보다 새 모델들(0.028~0.040)이 작았다. 결과가 덜 흔들리지만 평균이 낮다.
- 학습 시간은 같은 크기(s)에서도 1D-CNN의 약 2배였다. 그래프 합성곱은 관절마다, Transformer는 프레임 쌍마다 계산하기 때문이다.
- 이 데이터(학습 약 1500윈도우, 클래스 3개, 시간 창 30프레임)에서는 관절 연결 구조를 넣거나 주의를 쓰는 것이 시간축 합성곱만 쓰는 작은 모델보다 낫지 않았다. ST-GCN과 Transformer는 보통 수만 개 이상의 시퀀스로 학습하는 모델이라 데이터가 적은 것이 한 원인일 수 있다. 하이퍼파라미터는 계획대로 고르지 않았으므로 더 좋은 설정이 있을 수는 있다.

### 사후 결과 (GVHMR 입력, 참고용)
- MediaPipe 입력에서 평균이 더 높은 ST-GCN 크기는 l(0.386, s는 0.373)이어서 G_stgcn_l 설정을 GVHMR 좌표(`dataset_hmr`, `--kick-from dataset`)로 돌렸다(G_stgcn_hmr_post, 756.2초). 표 파일(`results/cv/G_compare_post.md`)은 예전 데이터 결과라 12/10에 지웠다. 새 데이터에서 입력을 GVHMR로 바꾼 숫자는 `results/cv/T_compare.md`에 있다.

| 기준 → 바꾼 것 | 무엇을 바꿨나 | 기준 평균 | 바꾼 것 평균 | 짝 차이 평균 | 오른 횟수 | 95% 구간 |
|---|---|---|---|---|---|---|
| E0_S_R7_cnn → E0_T_H2_cnn_hmr | 1D-CNN에서 입력 (MediaPipe → GVHMR) | 0.414 | 0.459 | +0.045 | 26/30 | [+0.028, +0.061] |
| G_stgcn_l → G_stgcn_hmr_post | ST-GCN에서 입력 (MediaPipe → GVHMR) | 0.386 | 0.407 | +0.021 | 19/30 | [-0.001, +0.043] |
| E0_T_H2_cnn_hmr → G_stgcn_hmr_post | GVHMR 입력에서 구조 (1D-CNN → ST-GCN) | 0.459 | 0.407 | -0.052 | 5/30 | [-0.075, -0.029] |

- 입력을 GVHMR로 바꾸면 1D-CNN은 +0.045(구간이 0 위), ST-GCN은 +0.021(구간이 0에 걸침) 올랐다. 구조를 ST-GCN으로 바꾸면 MediaPipe 입력에서 -0.028, GVHMR 입력에서 -0.052로 내려갔다.
- 이 데이터에서는 모델 구조를 그래프 합성곱으로 바꾸는 것보다 입력 좌표를 더 정확한 것으로 바꾸는 쪽이 점수에 더 도움이 됐다. 구조 효과는 어느 입력에서나 음수였고, 입력 효과는 두 모델 모두 양수였다.
- GVHMR 입력에서도 ST-GCN의 앞차기 재현율(0.20)이 1D-CNN(0.27)보다 낮았고 돌개차기차기도 0.61로 1D-CNN(0.71)보다 낮았다. 돌려차기는 0.41로 비슷했다.
- 사후 결과라 판단에는 쓰지 않는다. 본 결과의 판단(ST-GCN과 Transformer 모두 1D-CNN보다 낫지 않음, 최종 모델 그대로)은 바뀌지 않는다.
