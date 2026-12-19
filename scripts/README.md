# scripts

모든 명령은 이 폴더에서 실행한다 (`cd scripts`). 앞 글자와 번호는 만든 순서다. 각 파일 맨 위에 무엇을 하는지와 사용법을 적어 두었다.

## 분류 (보고서 1~5장)

| 단계 | 파일 | 하는 일 |
|---|---|---|
| 데이터 | `s0_download_sources.py`, `s0b_find_segments.py` | `sources.csv`의 유튜브 구간 받기, 발차기 구간 자동 찾기 (영상은 저장소에 없음) |
| | `s1_extract_keypoints.py` | 영상 → MediaPipe 3D 관절 33개 (결과 키포인트는 저장소에 있음) |
| | `s1b_postprocess.py`, `s1c_swapfix.py`, `motion_post.py` | 비교 실험용 후처리 좌표, 좌우 뒤바뀜 보정 |
| | `s2_build_dataset.py` | 키포인트 → 30프레임 윈도우 데이터셋 (`data/dataset/`) |
| 합성 | `k0_encode_prompts.py`, `k1_generate_kimodo.py`, `k1_make_colab.py`, `k2_kimodo_to_mediapipe.py` | Kimodo로 합성 발차기 만들기, MediaPipe 형식으로 바꾸기 |
| 학습·평가 | `models.py`, `common.py` | 모델(MLP, 1D-CNN 등)과 공용 함수 |
| | `s6_cv.py` | 채널 단위 5겹 교차검증 (모든 비교 실험) |
| | `s20_seed_compare.py`, `s21b_video_bootstrap.py` | 짝 비교 표, 영상 단위 부트스트랩 |
| | `s7_final.py` | 최종 모델 학습 + test 9영상 평가 (한 번만) |
| 그림·분석 | `s9_figures.py`, `s10_curves.py`, `s11_timeline_fig.py`, `s12_video_analysis.py`, `s14_dataset_table.py`, `s15_training_curves.py`, `s88_confusion_matrix.py`, `s90_report_figs.py`, `s91_slide_curves.py` | 보고서 그림과 표 |
| 데모 | `s89_predict.py` | 저장된 최종 모델로 예측 (키포인트 또는 새 영상) |
| | `s93_hyperframes_demo.py` | 제출 데모 영상 (HyperFrames) |
| | `s8_demo_overlay.py` | 예전 OpenCV 데모 화면 |
| 5.7절 Z 실험 | `z0_build_img.py`, `z9_motionbert.py`, `z_run_all.py`, `z_compare.py`, `z_ens_cv.py` | 마지막 정확도 실험 (GPU 컴퓨터용) |
| 평가 이후 | `s92_leg_post_exam.py`, `s94_post_exam_video_check.py` | 보고서 10장 |

초기 버전:
- `s3_train.py`, `s5_experiments.py`: 3.3절의 처음 고정 분할 실험(E1~E4, `results/early_split/`). `s3_train.py`는 다른 스크립트가 함수를 가져다 쓴다.
- `s4_demo_video.py`, `s13_test2.py`, `analyze_videos.py`: 지금은 쓰지 않는다. 과정 기록으로 남겼다.

## 캡처 추가 연구 (보고서 6장)

| 번호 | 내용 |
|---|---|
| `s16`~`s17` | AIST++ 정답으로 MediaPipe·후처리 정확도 |
| `s18`, `s19`, `s22`~`s25` | GVHMR 좌표 변환, 분류 비교, 후처리 붙이기, 빈 곳 채우기, 사람 확인, BVH |
| `s20_two_view`, `s21_depth_probe` | 카메라 2대, 깊이 지도 |
| `s26`, `s27`, `s32`, `s33` | 높이 복원과 공중 판정 |
| `s28`~`s30`, `s35`, `s36` | GEM-X 변환·평가, 추적 잇기, BVH, 발 미끄러짐 |
| `s40_*` | 카메라 각도(c02~c09) |
| `s50_*` | MADS 가라테·태극권 |
| `s60`, `s61` | 사람 고르기 |
| `s70`~`s73` | 디딤 판정, 골반 경로, 몸 크기 고정 |
| `s80`~`s87` | 움직이는 카메라, 긴 영상의 흐름, 디딤 재현율 |

한 명령으로 묶은 캡처 파이프라인은 [`../mocap/`](../mocap/README.md)에 있다.
