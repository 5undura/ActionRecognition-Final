# 파이널 프로젝트: 영상 기반 사람 동작 인식 (태권도 발차기 3종)

유튜브 영상(mp4) → MediaPipe BlazePose 3D 관절 33개 → 30프레임 윈도우 → PyTorch 분류기(1D-CNN) → 처음 보는 영상에 예측 결과 표시. 학습에는 동작 생성 모델 Kimodo로 만든 합성 발차기를 더한다.

- 클래스: `front_kick`(앞차기) / `roundhouse_kick`(돌려차기) / `tornado_kick`(회오리 발차기)
- 데이터: 유튜브 튜토리얼·시범 영상만 사용 (직접 촬영 없음). 영상 출처와 사용 구간은 `sources.csv`, 원본 영상은 올리지 않고 키포인트만 올림
- 평가: 채널(사람) 단위 5겹 교차검증, 발차기 윈도우 기준 balanced accuracy, 겹 배정 3가지 × 시드 3개(42/43/44) = 9번 평균 ± 표준편차
- 보고서 초안: `docs/report_draft.md`, 문제를 풀어 온 과정: `docs/process.md`
- 실험 기록: `docs/experiment_log.md`, 진행 상황: `docs/progress.md`

## 폴더 구조
```
provided/              교수님 제공 코드 원본 (수정하지 않음)
sources.csv            영상 id, 구간, 채널, 클래스, train/test, 제외 여부와 이유
scripts/
  common.py            공통 함수: npz 읽기, 빠진 프레임 처리, 윈도우 자르기, 정규화, 각도 특징
  s0_download_sources.py    (맥북) sources.csv의 유튜브 구간 내려받기·자르기
  s1_extract_keypoints.py   영상 폴더 → 관절 좌표 npz (3D + 2D)
  s1b_postprocess.py        제공 후처리 / 내 후처리(motion_post.py) 입력 만들기
  s2_build_dataset.py       npz → 데이터셋 (--source raw|provided|ours)
  models.py                 ActionMLP(제공 모델과 동일) / ActionLSTM / ActionCNN(1D-CNN, 최종)
  s3_train.py               학습 + test 평가 (제공 p3 + 클래스 수 버그 수정, LSTM, mps)
  s6_cv.py                  채널 단위 교차검증 (주 평가)
  s7_final.py               최종 모델 학습 + test 평가 + 데모 타임라인
  s8_demo_overlay.py        (맥북) 타임라인을 test 영상 위에 그려 데모 mp4
  s9_figures.py             보고서 그림
  k0/k1/k2_*.py             Kimodo(NVIDIA 동작 생성 모델)로 합성 발차기 만들기·변환
  s4_demo_video.py          영상 위에 예측 동작·확률 표시 → mp4 (시연 영상)
data/
  raw_keypoints/, test_keypoints/   키포인트 (git에 올림)
  raw_videos/, test_videos/, source_videos/   영상 (git에 안 올림)
results/               실험 결과 (보고서용)
```

## 실행 순서
```bash
cd scripts
python s0_download_sources.py      # (맥북) 유튜브 구간 → data/raw_videos, data/test_videos
python s1_extract_keypoints.py     # 영상 → 관절 좌표 (키포인트는 저장소에 들어 있으므로 여기부터 생략 가능)
python s1b_postprocess.py          # 후처리 입력 만들기 (비교 실험용)
python s2_build_dataset.py --source raw
python s2_build_dataset.py --source ours

# 교차검증 (채널 단위 5겹, 겹 배정 3가지 × 시드 3) → results/cv/
python s6_cv.py --tag R0_mlp_raw --model mlp --dataset dataset --fold-repeats 3 --save-preds   # 베이스라인
python s6_cv.py --tag R7_cnn_raw --model cnn --dataset dataset --fold-repeats 3 --save-preds   # 1D-CNN (합성 없이)

# 최종 모델 학습 + test 8영상 평가 + 데모 타임라인 → results/final/, checkpoints/ (test는 결정에 쓰지 않음, 평가 횟수는 docs/goals_and_rules.md)
python s7_final.py --tag final_cnn_raw --model cnn --dataset dataset
python s7_final.py --tag final_mlp_raw_baseline --model mlp --dataset dataset

# (선택) Kimodo 합성 동작: docs/kimodo_setup.md. 생성 결과는 data/kimodo_raw에 들어 있음
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise
python s6_cv.py --tag K1_synth_all --model cnn --dataset dataset --fold-repeats 3 --save-preds --synth synth_keypoints
python s7_final.py --tag final_cnn_raw_kimodo --model cnn --dataset dataset --synth synth_keypoints

python s9_figures.py --chain R0_mlp_raw R7_cnn_raw K1_synth_all --base R0_mlp_raw --final K1_synth_all   # 그림 → results/figures/
python s10_curves.py                            # 학습 곡선 → results/figures/curves.png
python s11_timeline_fig.py --tag final_cnn_raw_kimodo --videos 0KcjUUnD7Fg_75-165.0 RHvPB8NLPsg_8-17.0 8fIblMEcMec_26-32.0 BBSV6f2JNEA_35-59.0
python s8_demo_overlay.py --tag final_cnn_raw_kimodo   # (맥북, test 영상 필요) 데모 영상
```
CPU에서 돌리면 `OMP_NUM_THREADS=1`을 주고 여러 개를 동시에 돌리는 편이 빠르다. 교차검증 한 번(9회 학습)은 약 15분.

## 결과 요약
| | 교차검증 발차기 윈도우 BA | test 발차기 윈도우 BA | test 영상 |
|---|---|---|---|
| 베이스라인 MLP + 원본 좌표 | 0.380 ± 0.022 | 0.559 ± 0.045 | 3 / 8 |
| 1D-CNN + 원본 좌표 | 0.447 ± 0.026 | 0.557 ± 0.058 | 3 / 8 |
| 최종: 1D-CNN + 원본 좌표 + Kimodo 합성 동작 | 0.504 ± 0.034 | 0.566 ± 0.033 (사후 확인) | 4 / 8 |

실험 과정은 `docs/process.md`, 숫자는 `docs/experiment_log.md`.
