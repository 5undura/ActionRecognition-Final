# 관절 좌표로 태권도 발차기 세 종류 구분하기

AI & Machine Learning 2026-2 파이널 프로젝트. 유튜브 태권도 영상에서 MediaPipe로 3D 관절 33개를 뽑고, 1초(30프레임) 윈도우를 PyTorch 1D-CNN으로 분류해 **앞차기 · 돌려차기 · 돌개차기**를 구분한다. 학습에는 NVIDIA 동작 생성 모델 Kimodo로 만든 합성 발차기를 더했다.

```
유튜브 영상 → MediaPipe 3D 관절 33개 → 30프레임 윈도우 (간격 15) → 1D-CNN (+ Kimodo 합성 학습) → 발차기 3종 확률
```

## 결과

test는 학습에 한 번도 쓰지 않은 5개 채널의 9영상이다. 최종 모델을 정해 기록한 뒤 세 모델을 한 번만 평가했다.

| 모델 | 교차검증 발차기 BA | test 발차기 BA | test 영상 |
|---|---|---|---|
| 베이스라인 MLP (제공 모델) | 0.378 ± 0.034 | 0.548 | 3 / 9 |
| 1D-CNN | 0.404 ± 0.040 | 0.627 | 6 / 9 |
| **최종: 1D-CNN + Kimodo 합성** | **0.439 ± 0.036** | **0.646** | **8 / 9** |

- **발차기 BA**: 발목이 엉덩이 아래 0.4m보다 위에 있는 윈도우(실제로 차는 구간)만 본 balanced accuracy다. 우연 수준은 0.33이다.
- **교차검증**: 채널 단위 5겹, 겹 배정 3가지 × 시드 3 = 9번의 평균 ± 표준편차다.
- **test 영상**: 시드 3개 모델의 확률을 평균해 판정했다.
- 베이스라인 → 최종 짝 차이는 시드 10개, 30쌍에서 +0.065 [+0.053, +0.078]이고 29/30에서 올랐다(`results/cv/S_compare.md`).
- 남은 test 오답은 왼발로 찬 짧은 돌려차기 1개(f8G9)이고, 세 모델 모두 돌개차기로 틀렸다.

## 빠른 시작

Python 3.11, CPU만으로 된다. 키포인트, Kimodo 합성 결과, 학습된 최종 모델이 저장소에 들어 있어서 영상 없이 바로 돌릴 수 있다.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=1
cd scripts

python s89_predict.py --tag final_cnn_raw_kimodo ../data/test_keypoints/*/*.npz
```

마지막 명령은 저장된 최종 모델로 test 9영상을 예측한다. 영상별 판정과 확률이 출력되고(8/9), 몇 초면 끝난다.

- 보고서 숫자는 CPU 스레드 1개(`OMP_NUM_THREADS=1`)로 낸 값이다. 이 설정이 없으면 소수 셋째 자리가 달라질 수 있다(예: 베이스라인 0.378 대신 0.381).
- 같은 설정이라도 CPU와 GPU에서는 결과가 조금 다르다. 그래서 짝 비교는 같은 컴퓨터에서 낸 결과끼리만 했다(보고서 4.6, 8장).

## 다시 학습하고 평가하기

명령은 모두 `scripts/` 폴더에서 실행한다. 교차검증 하나(9번 학습)는 CPU로 약 15분 걸린다.

```bash
# 1. 데이터셋: 키포인트 → 30프레임 윈도우, 합성 발차기 → MediaPipe 형식
python s2_build_dataset.py --source raw
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise

# 2. 교차검증 (→ results/cv/)과 짝 비교 표
python s6_cv.py --tag R0_mlp_raw   --model mlp --dataset dataset --fold-repeats 3 --save-preds
python s6_cv.py --tag R7_cnn_raw   --model cnn --dataset dataset --fold-repeats 3 --save-preds
python s6_cv.py --tag K1_synth_all --model cnn --dataset dataset --fold-repeats 3 --save-preds --synth synth_keypoints
python s20_seed_compare.py --pairs R0_mlp_raw:R7_cnn_raw R7_cnn_raw:K1_synth_all R0_mlp_raw:K1_synth_all --out main_compare

# 3. 최종 모델 학습(시드 42·43·44) + test 평가 (→ checkpoints/, results/final/<tag>/)
python s7_final.py --tag final_mlp_raw_baseline --model mlp --dataset dataset
python s7_final.py --tag final_cnn_raw          --model cnn --dataset dataset
python s7_final.py --tag final_cnn_raw_kimodo   --model cnn --dataset dataset --synth synth_keypoints

# 4. 혼동 행렬 (→ results/confusion_matrix_all.png)
python s88_confusion_matrix.py
```

보고서의 나머지 표와 그림을 만드는 명령은 [`docs/reproduce.md`](docs/reproduce.md)에 순서대로 있다.

### 제공 코드와의 대응

| 제공 코드 (`provided/`) | 이 저장소 | 비고 |
|---|---|---|
| p1_create_raw_keypoints.py | s0_download_sources.py → s1_extract_keypoints.py | 키포인트가 저장소에 있어 생략 가능 |
| p1_2_post_processing.py | s1b_postprocess.py | 비교 실험에만 썼다. 차이가 없어서 최종 모델은 원본 좌표를 쓴다 |
| p2_create_dataset.py | s2_build_dataset.py | 같은 윈도우(30프레임, 간격 15), 영상 단위 분리 |
| p3_train_mlp.py | s6_cv.py, s7_final.py | 제공 MLP 구조와 1D-CNN |
| p4_predict.py | s89_predict.py, s93_hyperframes_demo.py | 저장된 모델로 예측, 데모 영상 |

## 데모 영상

제출한 데모 영상은 HyperFrames(HTML을 영상으로 렌더링하는 도구)로 만들었다. 구성은 소개 → 처리 흐름 → test 9영상 → 세 모델 비교이고, 약 2분 7초다.

화면 구성:
- 왼쪽 위: 지금 1초 윈도우의 예측과 세 클래스 확률
- 오른쪽 위: 정답
- 아래쪽: 영상 전체의 0.5초 단위 예측 띠
- 영상 끝: 판정과 CORRECT / WRONG

발차기 윈도우가 아닌 장면은 `Not judged`로 표시한다. Node.js와 ffmpeg가 필요하다.

```bash
python s93_hyperframes_demo.py --tag final_cnn_raw_kimodo --skeleton   # 영상 없이 뼈대로 (원본 영상 버전은 --skeleton 없이, s0으로 test 영상을 먼저 받는다)
cd ../demo_hf
npx --yes hyperframes@0.10.46 render -o ../results/final/final_cnn_raw_kimodo/demo_hf.mp4
```

새 영상 하나를 예측할 때는 `python s89_predict.py --tag final_cnn_raw_kimodo 내영상.mp4 --actual front_kick`을 쓴다. 영상은 저장소에 올리지 않는다.

## 폴더 구조

```
.
├── README.md
├── report/            제출 보고서 (final_report.pptx, 미리보기 PDF)
├── docs/              보고서 원고와 실험 기록 (아래 '문서')
├── scripts/           모든 코드. 단계별 목록은 scripts/README.md
├── provided/          교수님 제공 코드 원본 (수정하지 않음)
├── sources.csv        영상 주소·구간·채널·클래스·용도 (원본 영상은 올리지 않음)
├── data/
│   ├── raw_keypoints/     학습·검증 23영상의 MediaPipe 관절 좌표
│   ├── test_keypoints/    test 9영상의 관절 좌표
│   ├── kimodo_raw*/       Kimodo 합성 발차기
│   └── aist_*, mads_*, gvhmr_*, gemx_* ...   6장 추가 연구 (정답 데이터, 추정기 결과)
├── checkpoints/       최종 모델과 비교 모델 (final_*, 시드 42·43·44)
├── results/
│   ├── cv/                교차검증 결과와 짝 비교 표 (*_compare.md)
│   ├── final/             test 결과와 영상별 타임라인
│   ├── figures/, curves/, analysis/   보고서 그림, 학습 곡선, 영상별 분석
│   ├── early_split/       3.3절의 처음 고정 분할 실험 (E1~E4)
│   └── capture/, bvh/, track_select/, segments/   6장 추가 연구
├── mocap/             영상 하나 → BVH 모션 캡처 (6장, mocap/README.md)
├── colab/             Kimodo, GVHMR, GEM-X를 GPU에서 돌린 노트북·스크립트
├── tests/             GPU 없이 도는 시험
└── assets/fonts/      데모 글꼴 (Inter, SIL OFL)
```

분류 과제(보고서 1~5장)에 필요한 것은 `scripts/`, `data/raw_keypoints`, `data/test_keypoints`, `data/kimodo_raw`, `checkpoints/final_*`, `results/cv`, `results/final`뿐이다.

저장소는 약 2.3GB인데, 그중 약 1.8GB가 6장 추정기 출력(`data/gemx_out`, `data/gvhmr_out` 등)이다. 분류만 재현할 때는 `git clone --depth 1`로 받으면 조금 빠르다.

## 문서

| 문서 | 내용 |
|---|---|
| [`docs/report_draft.md`](docs/report_draft.md) | 보고서 원고 전체. **먼저 읽을 것.** 1~5장 분류, 6장 캡처 추가 연구, 10장 평가 이후 변경 사항 |
| [`docs/reproduce.md`](docs/reproduce.md) | 보고서 숫자와 그림을 다시 내는 명령 |
| [`docs/process.md`](docs/process.md) | 무엇을 왜 바꿨는지 순서대로 |
| [`docs/goals_and_rules.md`](docs/goals_and_rules.md) | 실험 전에 정한 목표와 채택 규칙 |
| [`docs/experiment_log.md`](docs/experiment_log.md) | 실험 기록 (12/9 데이터셋 변경 전 기록 포함) |
| `docs/mocap/`, `docs/plans/` | 6장 실험별 계획과 결과, 실험 전에 적어 둔 계획 |

## 추가 연구: 입력 좌표의 정확도와 모션 캡처 (보고서 6장)

분류기 입력과 최종 모델은 그대로 두고, 관절 좌표 자체의 정확도를 정답이 있는 데이터로 쟀다.

- AIST++ 30시퀀스에서 관절 위치 오차는 MediaPipe 126.0mm, GVHMR 85.1mm, GEM-X 62.6mm였다.
- 입력 좌표를 GVHMR로 바꾸면 분류도 크게 올랐다(MLP +0.144, 30쌍). 다만 영상 단위로 다시 재면 크기는 몇 개 영상에 기대고 있다(보고서 5.6, 10장).
- 이 결과로 영상 하나에서 BVH를 내는 캡처 파이프라인을 만들었다(GEM-X + 높이 복원 + 공중 판정 + 발 미끄러짐 보정). 사용법은 [`mocap/README.md`](mocap/README.md)에 있다.

## 라이선스와 출처

내가 쓴 코드는 MIT다(`LICENSE`). 제공 코드, GVHMR을 고친 `colab/gvhmr_batch.py`(비상업 전용), 외부 데이터(AIST++, MADS)는 각자의 조건을 따른다. 부품별 라이선스와 데이터 출처는 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)에 있다. 원본 영상, 외부 모델 가중치, SMPL 계열 몸 모델 파일은 저장소에 넣지 않았다.
