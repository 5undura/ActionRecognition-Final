# 전체 재현 명령과 폴더 구조

README를 줄이면서 옮겨 둔 상세본이다. 실험마다 쓴 옵션은 `results/cv/<tag>.json`의 `args`에도 그대로 저장돼 있다.

## 폴더 구조
```
provided/              교수님 제공 코드 원본 (수정하지 않음)
sources.csv            영상 id, 구간, 채널, 클래스, train/test, 제외 여부와 이유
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
  s90_report_figs.py        보고서 슬라이드용 그림 (클래스별 라벨 예시, 데모 캡처)
  s91_slide_curves.py       보고서 슬라이드용 학습 곡선 (results/figures/training_curves_slide.png)
  s15_training_curves.py    학습 과정 실험의 설정별 학습 곡선 (기준과 하나만 바꾼 설정을 나란히)
  s12_video_analysis.py     영상별 정답률과 부트스트랩 구간
  s14_dataset_table.py      데이터셋 영상별 표, Kimodo 예시 그림
  analyze_videos.py         영상별 몸 방향과 정답률 (초기 진단)
  s16_gt_fetch_aist.py      정답 3D 좌표가 있는 영상(AIST++) 받기 + MediaPipe 추출 (실험 C: 캡처 정확도)
  s17_gt_eval.py            MediaPipe 원본·후처리를 정답과 비교 (MPJPE, 관절 각도, 높이 등). --hmr gvhmr 로 GVHMR도
  s18_hmr_to_mediapipe.py   GVHMR 결과(SMPL-X 관절) → MediaPipe 33관절 npz (실험 H)
  s18_make_colab.py         GVHMR을 코랩에서 돌리는 노트북(colab/gvhmr_extract.ipynb) 만들기
  s19_hk_compare.py         입력 좌표만 바꾼 교차검증 결과의 짝 비교 (실험 H: MediaPipe 대 GVHMR)
  s22_hybrid.py             GVHMR에 내 후처리(높이 복원·발 고정·떨림 제거)를 붙인 하이브리드 평가 (실험 G)
  s23_prior_fill.py         동작 프라이어(1D-CNN)로 가려진 관절 채우기: 학습 + 평가 (실험 F)
  k0/k1/k2_*.py             Kimodo(NVIDIA 동작 생성 모델)로 합성 발차기 만들기·변환
  k1_make_colab.py          k1을 코랩에서 돌리는 노트북(colab/) 만들기
  s3_train.py, s5_experiments.py, s4_demo_video.py     초기 실험 E1~E4와 초기 데모 스크립트 (지금 데모는 s8)
data/
  raw_keypoints/, test_keypoints/   키포인트 (git에 올림)
  kimodo_raw/, kimodo_raw_extra/    Kimodo 생성 결과와 문장 벡터 (git에 올림. extra는 K4 실험용)
  raw_videos/, test_videos/, source_videos/   영상 (git에 안 올림)
  aist_keypoints/, aist_gt/         AIST++ 30시퀀스의 MediaPipe 키포인트와 정답 부분집합 (실험 C. 정답은 CC BY 4.0)
  dataset*/, synth_keypoints*/      s2, k2로 다시 만드는 중간 데이터 (git에 안 올림)
  gt_aist/                          AIST++ 주석 압축 파일과 영상 (git에 안 올림. 영상은 재배포 금지)
  gvhmr_out/, *_keypoints_hmr/, aist_keypoints_gvhmr/   GVHMR 결과와 33관절로 바꾼 것 (실험 H. 모두 git에 올림)
checkpoints/           최종 모델 (final_*)
results/
  cv/                  교차검증 결과. <tag>.json에 실행 옵션(args)이 같이 저장됨
  final/               test 결과와 데모 타임라인
  figures/, analysis/  보고서 그림과 영상별 분석
  curves/              학습 과정 실험의 epoch별 곡선 (s15)
  capture/             캡처 정확도 결과 (s17). aist_fps30.json, aist_fps60.json, summary.md
  early_split/         초기 고정 분할 실험(E1~E4) 결과와 experiments.md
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

# 최종 모델 학습 + test 9영상 평가 + 데모 타임라인 → results/final/, checkpoints/ (test는 결정에 쓰지 않음, 평가 횟수는 docs/goals_and_rules.md)
python s7_final.py --tag final_cnn_raw --model cnn --dataset dataset
python s7_final.py --tag final_mlp_raw_baseline --model mlp --dataset dataset

# (선택) Kimodo 합성 동작: docs/kimodo_setup.md. 생성 결과는 data/kimodo_raw에 들어 있음
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise
python s6_cv.py --tag K1_synth_all --model cnn --dataset dataset --fold-repeats 3 --save-preds --synth synth_keypoints
python s7_final.py --tag final_cnn_raw_kimodo --model cnn --dataset dataset --synth synth_keypoints

# 짝 비교 (같은 겹 배정·시드끼리, 부트스트랩 95% 구간) → results/cv/<out>.md
python s20_seed_compare.py --pairs R0_mlp_raw:R7_cnn_raw R7_cnn_raw:K1_synth_all R0_mlp_raw:K1_synth_all --out main_compare
python s21b_video_bootstrap.py                  # 영상 단위 부트스트랩 → results/cv/video_bootstrap.md
# 시드를 10개로 늘린 30쌍 비교 (4.6, 5.6): 같은 명령에 --seeds 42 ... 51 --deterministic
S10="--seeds 42 43 44 45 46 47 48 49 50 51 --deterministic --fold-repeats 3 --save-preds"
python s6_cv.py --tag S_R0_mlp --model mlp --dataset dataset $S10
python s6_cv.py --tag S_R7_cnn --model cnn --dataset dataset $S10
python s6_cv.py --tag S_K1_synth --model cnn --dataset dataset --synth synth_keypoints $S10
python s20_seed_compare.py --pairs S_R0_mlp:S_R7_cnn S_R7_cnn:S_K1_synth S_R0_mlp:S_K1_synth --out S_compare

# 학습 과정 실험 (4.3): T1~T8은 s6_cv.py 옵션(--lr, --weight-decay, --label-smoothing, --class-weight, --epochs, --leg-norm, --mirror),
# 옵티마이저·스케줄 O1~O3 (docs/plans/plan_optimizer.md)
python s6_cv.py --tag O1_sgd    --model cnn --fold-repeats 3 --optimizer sgd --lr 1e-2
python s6_cv.py --tag O2_adamw  --model cnn --fold-repeats 3 --optimizer adamw --weight-decay 1e-2
python s6_cv.py --tag O3_cosine --model cnn --fold-repeats 3 --scheduler cosine
python s20_seed_compare.py --pairs R7_cnn_raw:O1_sgd R7_cnn_raw:O2_adamw R7_cnn_raw:O3_cosine --out O_compare
# 평가 이후 (보고서 10장): 최종 설정 + 차는 다리 정렬
python s6_cv.py --tag P1_K1_leg --model cnn --dataset dataset --fold-repeats 3 --save-preds --synth synth_keypoints --leg-norm
python s20_seed_compare.py --pairs K1_synth_all:P1_K1_leg --out P_compare
python s92_leg_post_exam.py K1_synth_all P1_K1_leg
python s94_post_exam_video_check.py    # 평가 이후: 추정기 비교의 영상 단위 검증, J9-r 분석 → results/analysis/post_exam_video_check.md
# 보고서 표 1과 부록 표 A1의 짝 차이·구간 (모든 9번 실험을 한 표로)
python s20_seed_compare.py --pairs R0_mlp_raw:R8_lstm_raw R0_mlp_raw:R7_cnn_raw R7_cnn_raw:R4_cnn_ours R7_cnn_raw:R6_cnn_raw_idle \
    R7_cnn_raw:T1_lr3e-4 R7_cnn_raw:T2_wd R7_cnn_raw:T7_ep5 R7_cnn_raw:T6_ep20 \
    R7_cnn_raw:O1_sgd R7_cnn_raw:O2_adamw R7_cnn_raw:O3_cosine R7_cnn_raw:T3_ls \
    R7_cnn_raw:T4_cw R7_cnn_raw:K1_synth_all R0_mlp_raw:K1_synth_all R0_mlp_raw:R1_mlp_ours \
    R0_mlp_raw:R2_mlp_raw_idle R7_cnn_raw:T5_leg R7_cnn_raw:T8_mirror R7_cnn_raw:K2_synth_round \
    K1_synth_all:K3_synth_clean K1_synth_all:K4_synth_more K1_synth_all:R05_synth_ratio K1_synth_all:R10_synth_ratio \
    K1_synth_all:R15_synth_ratio K1_synth_all:N1_k1_mirror K1_synth_all:N2_k1_normalize K1_synth_all:N3_k1_kickfilter \
    K1_synth_all:N4_k1_epoch1 K1_synth_all:L45_k1_seq45 K1_synth_all:L60_k1_seq60 K1_synth_all:V1_speed_all \
    K1_synth_all:V2_speed_synth K1_synth_all:V3_speed_real K1_synth_all:V4_speed_synth_fr K1_synth_all:V5_speed_all_fr \
    R0_mlp_raw:W3_swapfix_mlp R7_cnn_raw:W2_swapfix_cnn K1_synth_all:W1_swapfix_kimodo --out table1_compare
# 4.6의 GPU 확인: 실습실 GPU에서 돌린 같은 세 설정(E0_S_*)의 30쌍 비교
python s20_seed_compare.py --pairs E0_S_R0_mlp:E0_S_R7_cnn E0_S_R7_cnn:E0_S_K1_synth E0_S_R0_mlp:E0_S_K1_synth --out S_compare_gpu

# 마지막 정확도 실험 Z (5.7, docs/plans/plan_accuracy_z.md): z_run_all.py, z_ens_cv.py, z_compare.py. 최종 모델은 바꾸지 않았다

# 그림과 분석 → results/figures/, results/analysis/
python s9_figures.py --base R0_mlp_raw --final K1_synth_all --chain R0_mlp_raw R8_lstm_raw R7_cnn_raw R4_cnn_ours R6_cnn_raw_idle \
    T1_lr3e-4 T2_wd T7_ep5 T6_ep20 T3_ls T4_cw O1_sgd O2_adamw O3_cosine K1_synth_all
python s10_curves.py                            # 학습 곡선 → results/figures/curves.png
python s15_training_curves.py --config all --plot    # 학습 과정 실험의 곡선 → results/curves/, results/figures/training_curves.png
python s11_timeline_fig.py --tag final_cnn_raw_kimodo --videos AL09XBAL4i8_143.2-196.5 RHvPB8NLPsg_8-17.0 f8G9l5L7T24_8-14.0
python s12_video_analysis.py R0_mlp_raw R7_cnn_raw K1_synth_all     # 영상별 분석 → results/analysis/per_video.md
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
python s18_hmr_to_mediapipe.py         # → data/raw_keypoints_hmr, test_keypoints_hmr, aist_keypoints_gvhmr
python s17_gt_eval.py --hmr gvhmr      # AIST++에서 GVHMR 대 MediaPipe (H-C)
python s2_build_dataset.py --source hmr      # → data/dataset_hmr (윈도우가 data/dataset 과 1:1로 같아야 함)
# 5.6의 GVHMR 줄: 차는 사람을 고른 좌표(--select)로, 겹 배정 3 × 시드 10(위의 S10), GPU 결정적 실행. 기준은 같은 GPU에서 다시 돌린 MediaPipe 입력(E0_S_*)
python s6_cv.py --tag E0_S_R0_mlp --model mlp --dataset dataset $S10
python s6_cv.py --tag E0_S_R7_cnn --model cnn --dataset dataset $S10
python s6_cv.py --tag E0_S_K1_synth --model cnn --dataset dataset --synth synth_keypoints $S10
python s6_cv.py --tag T_H1_mlp_hmr --model mlp --dataset dataset_hmr --kick-from dataset $S10
python s6_cv.py --tag T_H2_cnn_hmr --model cnn --dataset dataset_hmr --kick-from dataset $S10
python s6_cv.py --tag T_H3_cnn_hmr_synth --model cnn --dataset dataset_hmr --kick-from dataset --synth synth_keypoints $S10
# 5.6의 ST-GCN, Transformer 줄도 같은 GPU에서 E0_S_* 기준과 짝 비교한다
python s6_cv.py --tag G_stgcn_s --model stgcn --model-size s --dataset dataset $S10
python s6_cv.py --tag G_stgcn_l --model stgcn --model-size l --dataset dataset $S10
python s6_cv.py --tag G_tf_s --model transformer --model-size s --dataset dataset $S10
python s6_cv.py --tag G_tf_l --model transformer --model-size l --dataset dataset $S10
python s6_cv.py --tag G_stgcn_synth --model stgcn --model-size l --dataset dataset --synth synth_keypoints $S10
python s6_cv.py --tag G_tf_synth --model transformer --model-size l --dataset dataset --synth synth_keypoints $S10
python s20_seed_compare.py --pairs E0_S_R7_cnn:G_stgcn_s E0_S_R7_cnn:G_stgcn_l E0_S_R7_cnn:G_tf_s E0_S_R7_cnn:G_tf_l E0_S_K1_synth:G_stgcn_synth E0_S_K1_synth:G_tf_synth --out G_compare
python s20_seed_compare.py --pairs E0_S_R0_mlp:T_H1_mlp_hmr E0_S_R7_cnn:T_H2_cnn_hmr E0_S_K1_synth:T_H3_cnn_hmr_synth --out T_compare
python s7_final.py --tag posthoc_cnn_hmr_kimodo --model cnn --dataset dataset_hmr --kick-from dataset --synth synth_keypoints   # 12/9 데이터셋 변경 전에 한 test 사후 확인 (mlp, cnn도 같은 방식). 결과 폴더는 올리지 않았고 보고서 숫자에 쓰지 않음

# (추가 실험 G) 하이브리드: GVHMR + 내 후처리. data/gvhmr_out/aist (GVHMR 원본 결과)가 필요하다 → results/capture/hybrid.md, results/figures/capture_hybrid.png
python s22_hybrid.py                   # 약 15초

# (추가 실험 F) 동작 프라이어로 빈 곳 채우기. 학습에 AIST++ 주석 전체(data/gt_aist/keypoints3d, s16이 받음)와 torch가 필요하다
python s23_prior_fill.py               # v1·v2 학습(CPU 각 약 10분) + 평가 → checkpoints/prior_fill_v*.pth, results/capture/prior_fill.md, results/figures/prior_fill.png
python s23_prior_fill.py --eval-only   # 저장된 모델로 평가만
```
- 위 chain 그림에 들어가는 태그(R1, R2, T1 등)와 보고서의 나머지 실험은 `s6_cv.py`의 옵션만 바꿔 돌린 것이다. 실험마다 쓴 옵션은 `results/cv/<tag>.json`의 `args`에 그대로 저장돼 있고, 실험의 순서와 이유는 `docs/experiment_log.md`에 있다.
- K3, K4에 쓴 합성 데이터(`synth_keypoints_clean`, `synth_keypoints_k4`)를 만드는 명령은 `docs/kimodo_setup.md`에 있다.
- 영상 후보를 자동 검사하는 데 쓴 `find_videos.py`는 별도 과제 저장소 `5undura/MotionPostProcessing`의 `scripts/find_videos.py`다.
- `s3_train.py`를 가져다 쓰는 스크립트가 있어서(`predict_probs`) 초기 실험 코드도 지우지 않았다.
CPU에서 돌리면 `OMP_NUM_THREADS=1`을 주고 여러 개를 동시에 돌리는 편이 빠르다. 교차검증 한 번(9회 학습)은 약 15분.
