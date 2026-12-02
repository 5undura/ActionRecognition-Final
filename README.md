# 파이널 프로젝트: 영상 기반 사람 동작 인식 (태권도 발차기 3종)

유튜브 영상에서 MediaPipe BlazePose로 3D 관절 33개를 뽑고, 30프레임 윈도우로 잘라 PyTorch 분류기(1D-CNN)를 학습한 뒤, 처음 보는 영상 위에 예측 결과를 표시한다. 학습에는 동작 생성 모델 Kimodo로 만든 합성 발차기를 더한다.

- 클래스: `front_kick`(앞차기) / `roundhouse_kick`(돌려차기) / `tornado_kick`(회오리 발차기)
- 데이터: 유튜브 튜토리얼·시범 영상만 사용 (직접 촬영 없음). 영상 출처와 사용 구간은 `sources.csv`, 원본 영상은 올리지 않고 키포인트만 올림
- 평가: 채널(사람) 단위 5겹 교차검증, 발차기 윈도우 기준 balanced accuracy, 겹 배정 3가지 × 시드 3개(42/43/44) = 9번 평균 ± 표준편차
- 보고서: `docs/report_draft.md`, 문제를 풀어 온 과정: `docs/process.md`
- 실험 기록: `docs/experiment_log.md`, 진행 상황: `docs/progress.md`

## 폴더 구조
```
provided/              교수님 제공 코드 원본 (수정하지 않음)
sources.csv            영상 id, 구간, 채널, 클래스, train/test/test2, 제외 여부와 이유
scripts/
  common.py            공통 함수: npz 읽기, 빠진 프레임 처리, 윈도우 자르기, 정규화, 각도 특징
  s0_download_sources.py    (맥북) sources.csv의 유튜브 구간 내려받기·자르기
  s1_extract_keypoints.py   영상 폴더 → 관절 좌표 npz (3D + 2D)
  s1b_postprocess.py        제공 후처리 / 내 후처리(motion_post.py) 입력 만들기
  motion_post.py            별도 과제(5undura/MotionPostProcessing)에서 만든 후처리 복사본
  s1c_swapfix.py            MediaPipe 좌우 뒤바뀜 보정 (W 실험, 미채택)
  s2_build_dataset.py       npz → 데이터셋 (--source raw|provided|ours|swapfix, --seq 윈도우 길이)
  models.py                 ActionMLP(제공 모델과 동일) / ActionLSTM / ActionCNN(1D-CNN, 최종)
  s6_cv.py                  채널 단위 교차검증 (주 평가)
  s7_final.py               최종 모델 학습 + test 평가 + 데모 타임라인
  s8_demo_overlay.py        (맥북) 타임라인을 test 영상 위에 그려 데모 mp4
  s9_figures.py, s10_curves.py, s11_timeline_fig.py    보고서 그림 (실험 흐름·혼동 행렬·차는 다리 / 학습 곡선 / test 타임라인)
  s15_training_curves.py    학습 과정 실험의 설정별 학습 곡선 (기준과 하나만 바꾼 설정을 나란히)
  s12_video_analysis.py     영상별 정답률과 부트스트랩 구간
  s13_test2.py              test2 평가 (모델 확정 후 한 번만)
  s14_dataset_table.py      데이터셋 영상별 표, Kimodo 예시 그림
  analyze_videos.py         영상별 몸 방향과 정답률 (초기 진단)
  s16_gt_fetch_aist.py      정답 3D 좌표가 있는 영상(AIST++) 받기 + MediaPipe 추출 (실험 C: 캡처 정확도)
  s17_gt_eval.py            MediaPipe 원본·후처리를 정답과 비교 (MPJPE, 관절 각도, 높이 등). --hmr gvhmr 로 GVHMR도
  s18_hmr_to_mediapipe.py   GVHMR 결과(SMPL-X 관절) → MediaPipe 33관절 npz (실험 H)
  s18_make_colab.py         GVHMR을 코랩에서 돌리는 노트북(colab/gvhmr_extract.ipynb) 만들기
  s19_hk_compare.py         입력 좌표만 바꾼 교차검증 결과의 짝 비교 (실험 H: MediaPipe 대 GVHMR)
  k0/k1/k2_*.py             Kimodo(NVIDIA 동작 생성 모델)로 합성 발차기 만들기·변환
  k1_make_colab.py          k1을 코랩에서 돌리는 노트북(colab/) 만들기
  s3_train.py, s5_experiments.py, s4_demo_video.py     초기 실험 E1~E4와 초기 데모 스크립트 (지금 데모는 s8)
data/
  raw_keypoints/, test_keypoints/, test2_keypoints/   키포인트 (git에 올림)
  kimodo_raw/, kimodo_raw_extra/    Kimodo 생성 결과와 문장 벡터 (git에 올림. extra는 K4 실험용)
  raw_videos/, test_videos/, source_videos/   영상 (git에 안 올림)
  aist_keypoints/, aist_gt/         AIST++ 30시퀀스의 MediaPipe 키포인트와 정답 부분집합 (실험 C. 정답은 CC BY 4.0)
  dataset*/, synth_keypoints*/      s2, k2로 다시 만드는 중간 데이터 (git에 안 올림)
  gt_aist/                          AIST++ 주석 압축 파일과 영상 (git에 안 올림. 영상은 재배포 금지)
  gvhmr_out/, *_keypoints_hmr/, aist_keypoints_gvhmr/   GVHMR 결과와 33관절로 바꾼 것 (실험 H. 바꾼 것만 git에 올림)
checkpoints/           최종 모델 (final_*)
results/
  cv/                  교차검증 결과. <tag>.json에 실행 옵션(args)이 같이 저장됨
  final/               test, test2 결과와 데모 타임라인
  figures/, analysis/  보고서 그림과 영상별 분석
  curves/              학습 과정 실험의 epoch별 곡선 (s15)
  capture/             캡처 정확도 결과 (s17). aist_fps30.json, aist_fps60.json, summary.md
  E1_*~E4_*/, experiments.md   초기 실험(E1~E4) 결과
```

## 실행 순서
```bash
cd scripts
python s0_download_sources.py      # (맥북) 유튜브 구간 → data/raw_videos, data/test_videos
python s1_extract_keypoints.py     # 영상 → 관절 좌표 (키포인트는 저장소에 들어 있으므로 여기부터 생략 가능)
python s1b_postprocess.py          # 후처리 입력 만들기 (비교 실험용)
python s2_build_dataset.py --source raw
python s2_build_dataset.py --source ours     # 후처리 입력 비교(R1, R4)에만 필요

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

# 그림과 분석 → results/figures/, results/analysis/
python s9_figures.py --base R0_mlp_raw --final K1_synth_all --chain R0_mlp_raw R1_mlp_ours R2_mlp_raw_idle R7_cnn_raw R4_cnn_ours R6_cnn_raw_idle \
    T1_lr3e-4 T2_wd T3_ls T4_cw T5_leg T6_ep20 T8_mirror K1_synth_all K2_synth_round K3_synth_clean
python s10_curves.py                            # 학습 곡선 → results/figures/curves.png
python s15_training_curves.py --config all --plot    # 학습 과정 실험의 곡선 → results/curves/, results/figures/training_curves.png (CPU 약 20분)
python s11_timeline_fig.py --tag final_cnn_raw_kimodo --videos 0KcjUUnD7Fg_75-165.0 RHvPB8NLPsg_8-17.0 8fIblMEcMec_26-32.0 BBSV6f2JNEA_35-59.0
python s12_video_analysis.py R0_mlp_raw R7_cnn_raw K1_synth_all     # 영상별 분석 → results/analysis/per_video.md
python s13_test2.py                             # test2 3영상 평가 → results/final/test2.md
python s14_dataset_table.py                     # 영상별 표 → results/dataset_videos.md
python s8_demo_overlay.py --tag final_cnn_raw_kimodo   # (맥북, test 영상 필요) 데모 영상

# (추가 실험 C) 캡처 정확도: 정답이 있는 AIST++ 영상으로 MediaPipe와 후처리를 평가 → results/capture/, results/figures/capture_*.png
# 키포인트와 정답 부분집합이 저장소에 들어 있으므로 s17만 돌려도 된다. s16은 주석 876MB와 영상 30개(약 0.5GB)를 받는다. 사용 전에 AIST Dance DB 약관을 읽고 신청서를 낸다 (스크립트 맨 위 주소)
python s16_gt_fetch_aist.py            # 받기 + 30fps 추출 (CPU 4코어 약 14분)
python s16_gt_fetch_aist.py --step 1   # 60fps 그대로 추출 (약 22분)
python s17_gt_eval.py                  # 30fps 평가 + 표 + 그림 (약 1분)
python s17_gt_eval.py --fps 60

# (추가 실험 H) 몸 모델 기반 추정기 GVHMR. 계획과 결과는 docs/experiment_log.md의 H 절. 바꾼 좌표가 저장소에 있으므로 s17부터 돌리면 된다
python s18_make_colab.py               # colab/gvhmr_extract.ipynb 다시 만들기 (colab/gvhmr_batch.py 를 넣어서)
#   코랩(T4)에서 노트북 실행 → 구글 드라이브 MoCap/gvhmr_out/ 에 영상마다 npz. 이 폴더를 data/gvhmr_out/ 로 내려받는다
python s18_hmr_to_mediapipe.py --self-test   # 좌표 부호 확인
python s18_hmr_to_mediapipe.py         # → data/raw_keypoints_hmr, test_keypoints_hmr, test2_keypoints_hmr, aist_keypoints_gvhmr
python s17_gt_eval.py --hmr gvhmr      # AIST++에서 GVHMR 대 MediaPipe (H-C)
python s2_build_dataset.py --source hmr      # → data/dataset_hmr (윈도우가 data/dataset 과 1:1로 같아야 함)
python s6_cv.py --tag H1_mlp_hmr --model mlp --dataset dataset_hmr --fold-repeats 3 --save-preds --kick-from dataset   # H-K
python s6_cv.py --tag H2_cnn_hmr --model cnn --dataset dataset_hmr --fold-repeats 3 --save-preds --kick-from dataset
python s6_cv.py --tag H3_cnn_hmr_synth --model cnn --dataset dataset_hmr --fold-repeats 3 --save-preds --kick-from dataset --synth synth_keypoints
python s6_cv.py --tag H3b_cnn_hmr_synth_clean --model cnn --dataset dataset_hmr --fold-repeats 3 --save-preds --kick-from dataset --synth synth_keypoints_clean
python s19_hk_compare.py --pairs R0_mlp_raw:H1_mlp_hmr R7_cnn_raw:H2_cnn_hmr K1_synth_all:H3_cnn_hmr_synth H3_cnn_hmr_synth:H3b_cnn_hmr_synth_clean \
    --exclude rERjXT_2xTo_54-79.0 RlxAAeqyAmA_38-52.0      # 짝 비교 → results/cv/H_compare.md
python s7_final.py --tag posthoc_cnn_hmr_kimodo --model cnn --dataset dataset_hmr --kick-from dataset --synth synth_keypoints   # test 사후 확인 (mlp, cnn도 같은 방식)
```
- 위 chain 그림에 들어가는 태그(R1, R2, T1 등)와 보고서의 나머지 실험은 `s6_cv.py`의 옵션만 바꿔 돌린 것이다. 실험마다 쓴 옵션은 `results/cv/<tag>.json`의 `args`에 그대로 저장돼 있고, 실험의 순서와 이유는 `docs/experiment_log.md`에 있다.
- K3, K4에 쓴 합성 데이터(`synth_keypoints_clean`, `synth_keypoints_k4`)를 만드는 명령은 `docs/kimodo_setup.md`에 있다.
- 영상 후보를 자동 검사하는 데 쓴 `find_videos.py`는 별도 과제 저장소 `5undura/MotionPostProcessing`의 `scripts/find_videos.py`다.
- `s3_train.py`를 가져다 쓰는 스크립트가 있어서(`predict_probs`) 초기 실험 코드도 지우지 않았다.
CPU에서 돌리면 `OMP_NUM_THREADS=1`을 주고 여러 개를 동시에 돌리는 편이 빠르다. 교차검증 한 번(9회 학습)은 약 15분.

## 결과 요약
| | 교차검증 발차기 윈도우 BA | test 발차기 윈도우 BA | test 영상 |
|---|---|---|---|
| 베이스라인 MLP + 원본 좌표 | 0.380 ± 0.022 | 0.559 ± 0.045 | 3 / 8 |
| 1D-CNN + 원본 좌표 | 0.447 ± 0.026 | 0.557 ± 0.058 | 3 / 8 |
| 최종: 1D-CNN + 원본 좌표 + Kimodo 합성 동작 | 0.504 ± 0.034 | 0.566 ± 0.033 (사후 확인) | 4 / 8 |

실험 과정은 `docs/process.md`, 숫자는 `docs/experiment_log.md`.

추가 실험 (최종 모델은 그대로, 보고서 5.7, 5.8)
| AIST++ 30시퀀스 | MediaPipe 원본 | 내 후처리 | GVHMR |
|---|---|---|---|
| MPJPE [mm] | 126.0 | 129.2 | 85.1 |
| PA-MPJPE [mm] | 84.7 | 81.9 | 54.0 |

| 입력만 바꾼 교차검증 (발차기 BA) | MediaPipe 좌표 | GVHMR 좌표 | 짝 차이 |
|---|---|---|---|
| MLP | 0.380 | 0.459 | +0.079 (9/9) |
| 1D-CNN | 0.447 | 0.481 | +0.033 (7/9) |
| 1D-CNN + Kimodo | 0.504 | 0.532 | +0.029 (6/9) |

## 외부 데이터 출처 (실험 C, H)
- AIST++ 3D 관절 좌표와 카메라 파라미터: Li, Yang, Ross, Kanazawa, "AI Choreographer: Music Conditioned 3D Dance Generation with AIST++", ICCV 2021. 주석은 Google LLC, CC BY 4.0 (https://google.github.io/aistplusplus_dataset/). `data/aist_gt/`는 그중 30시퀀스의 3D 관절 좌표와 c01 카메라 파라미터만 골라 npz로 바꾼 것이다.
- 영상: AIST Dance Video Database (Tsuchida, Fukayama, Hamasaki, Goto, ISMIR 2019, https://aistdancedb.ongaaccel.jp). 연구용으로 받아 MediaPipe 추출에만 썼고 저장소에는 올리지 않았다. `data/aist_keypoints/`는 그 영상에서 내가 뽑은 관절 좌표다.
- GVHMR: Shen 등, "World-Grounded Human Motion Recovery via Gravity-View Coordinates", SIGGRAPH Asia 2024 (https://github.com/zju3dv/GVHMR, 교육·연구·비영리용). 몸 모델 SMPL, SMPL-X는 각 사이트에 가입해 직접 받아야 하고 재배포할 수 없어서 저장소에 올리지 않는다. 저장소에는 GVHMR이 낸 관절 좌표만 둔다.
