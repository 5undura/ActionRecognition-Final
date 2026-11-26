# 파이널 프로젝트: 영상 기반 사람 동작 인식 (AI & ML 수업)

## 이 프로젝트가 뭔지
- 수업(AI & Machine Learning, 2026-2) 파이널 프로젝트.
- 내가 직접 찍은 동작 영상으로 데이터셋을 만들고, 영상을 보고 동작 이름을 맞히는 AI를 학습한다.
- 파이프라인: 영상(mp4) → MediaPipe BlazePose로 관절 33개 3D 좌표 추출 → 30프레임 단위 시퀀스로 자르기 → PyTorch 분류기 학습 → 처음 보는 영상으로 예측 + 시각화

## 교수님 필수 요구사항 (13주차 PPT 75~89쪽이 최신, 자세한 건 `docs/course_requirements.md`)
- 동작 클래스 **최소 3개**
- 클래스당 **서로 다른 영상 최소 5개** (10주차엔 10개였다가 13주차에 5개로 바뀜)
- 모델은 **제공된 베이스라인 MLP와 비교**해야 함
- **일정**: 13주차 계획 제출(클래스·이유 한 문단·데이터 수집 계획, **14주차 전 마감**) → 14주차 데이터 수집 완료 + **베이스라인 MLP 정확도 제출**
  → 15주차 주말까지 최종 제출(보고서·GitHub·데모 영상) → 16주차 수·목·금 **개인 서술형 평가**(감독하, 2시간, 5문항, 범위 = 내 보고서 전체)
- GitHub: 작업 중 Private, **최종 제출 때 Public**. **원본 영상은 올리지 말고 키포인트 파일만**
- 데모 영상: 1~3분, 학습에 안 쓴 영상, 라벨이 영상 위에, 모든 클래스 1번 이상, **틀리는 장면 최소 1개**
- 보고서 배점: 데이터셋 25 / 모델과 실험 35 / 분석과 시각화 25 / 재현성 15. 논문 심사처럼, 모든 선택의 근거는 실험 결과
- 입력: MediaPipe 3D 관절 좌표 / 모델: PyTorch 분류기
- 평가: **학습에 쓰지 않은 영상**으로 테스트
- 시각화: **영상 위에 예측한 동작 이름 표시**
- 분석: 성공 사례와 실패 사례 논의
- 제출물: 소스 코드 + 학습된 모델, 데이터셋과 라벨 정보, 처음 보는 영상으로 만든 시연 영상, 기술 보고서(방법·실험·분석)
- 배점: 프로젝트 + 보고서 80%, **개인 서술형 평가 20%** (13주차에 구술 → 서술형으로 확정. 답변이 보고서와 안 맞으면 보고서 감점)
- AI 도구 사용 허용. 단, **내가 구현을 이해하고 설명할 수 있어야 함** → 코드를 바꿀 때마다 무엇을 왜 바꿨는지 쉽게 설명해 줘.
- 수업에서 다른 모델을 써도 된다고 함.

## 제공된 코드 (scripts/)
- `p1_create_raw_keypoints.py`: 유튜브 URL만 받아서 다운로드 + 좌표 추출. **내가 찍은 로컬 영상을 처리하는 기능이 없음.** 결과가 동작별 폴더로 안 나뉨.
- `p2_create_dataset.py`: `data/raw_keypoints/<동작>/*.npz` → SEQ_LENGTH=30, STRIDE=15로 자르고 **영상 단위로** train/val 분리(VAL_RATIO=0.2). 그대로 써도 됨.
- `p3_train_mlp.py`: MLP(Flatten → 2970 → 128 → 64 → 클래스). **버그: `ActionMLP()`가 num_classes=2로 고정** → 3클래스면 에러. labels.json에서 클래스 수를 읽게 고쳐야 함.
- `p4_predict.py`: 예측 + viser 3D 뼈대 표시 + Unity CSV 저장. **영상 위에 라벨을 표시하는 기능이 없음** (필수 조건).
- `environment.yml`에 **PyTorch가 빠져 있음.**
- `ex2_mnist.py`는 별도 과제(MNIST)용이라 이 프로젝트와 무관.

## 보고서 원칙 (교수님 강조, 2026-11-19)
- 모델 구조 분석만이 아니라 **학습 과정 자체를 바꾼 실험**(손실 함수, 학습률·스케줄, 옵티마이저 등)도 중요하다.
- 각 변경은 **특정 실험으로 before → after를 보여주며** 설명한다: 같은 데이터·분할·시드, **한 번에 하나만** 바꾸고, 학습 곡선과 test 결과를 나란히.

### 실험 D: 학습 과정 바꾸기 (B의 LSTM을 기준으로, 하나씩)
| 바꾸는 것 | before | after | 확인할 것 |
|---|---|---|---|
| 학습률 | Adam 1e-3 고정 | 3e-4 / 3e-3, 또는 OneCycle·cosine 스케줄 | 수렴 속도, 최종 val/test, loss 곡선 흔들림 |
| 손실 함수 | CrossEntropy | + label smoothing 0.1 / 클래스 가중치 | 과신(틀린 답 확신도), 클래스 불균형 |
| 정규화·과적합 | 없음 | dropout·weight decay·early stopping | train-val 차이(과적합) |
| 입력 전처리 | raw 좌표 | 몸 크기 정규화, 속도(프레임 차이) 추가, MotionPostProcessing 후처리 좌표 | 다른 사람·거리에서 찍은 test 영상 성능 |
| 데이터 증강 | 없음 | 좌우 반전, 작은 회전·잡음, 속도 변화 | 라벨 영상이 적을 때(가설 2) |
→ `s3_train.py`에 옵션으로 추가해서 결과를 `results/<tag>/`에 자동 저장 (아직 미구현)

## 11주차 추가 내용 (PPT 59~70쪽)
- **p1_2_post_processing.py** (새로 받은 파일, 원본: `AI_ML_UnityProject/AI_ML_Python_Final/final_project/scripts/`): raw 관절 좌표의 높이를 보정해 발을 바닥(y=0)에 세우고, `data/processed/`에 `_raw.npy`, `_target.npy`, Unity용 `_target.csv` 저장.
  → 이 파일을 개선하는 건 **별도 과제** (`5undura/MotionPostProcessing`). 거기서 만든 후처리를 이 프로젝트 입력에도 쓸 수 있음 (raw vs 후처리 입력 비교 실험 가능).
- **Unity로 결과 보여주기** (Apply the Results): Unity 프로젝트(`AI_ML_UnityProject/AI_ML_Unity_Final/UnityProject`, 씬 `Assets/Scenes/BlazePose`)에서
  1) 프로젝트 설정 → 2) Play 모드에서 모션 CSV 갱신 → 3) 리깅된 캐릭터로 모션 시각화 → 4) 시연 영상 녹화.
  교수님 말로는 현재 버전에 큰 문제 없음. 시연 영상에 Unity 캐릭터 + 예측 동작 이름을 함께 보여주면 좋음.
- Unity 프로젝트는 용량이 커서(약 340MB) git에 올리지 않음.

## 작업 규칙
- **원본 제공 파일은 수정하지 말고**, 고친 버전은 새 파일로 만든다.
- 단계마다 git 커밋한다. 저장소는 비공개(private).
- 실험 결과(정확도, 손실 곡선, 혼동 행렬, 설정값)는 `results/`에 자동 저장해서 보고서에 바로 쓸 수 있게 한다.
- 비교 실험은 **같은 데이터, 같은 train/val/test 분리, 같은 시드**로 공정하게 한다.
- 맥북(Apple Silicon)에서 돌린다 → 가능하면 `mps` 사용.

## 확정 실험 계획 (2026-11-26) → `docs/progress.md`, 실행은 `scripts/s5_experiments.py`
E1 MLP 베이스라인 → E2 LSTM(모델) → E3 원본/제공 후처리/내 후처리 입력(데이터) → E4 좌우 반전 + 정규화(학습 방법), 시드 3개 평균±편차.
영상은 직접 촬영하지 않고 유튜브만 사용, 테스트는 학습과 다른 채널. 아래 A→B→C 계획 중 C(JEPA)는 '시간 남으면'으로 내림.

## (이전) 실험 계획: A → B → C (어느 단계에서 멈춰도 제출 가능하게)
| 실험 | 모델 구조 | 학습 방식 | 비교 의미 |
|---|---|---|---|
| A | MLP (교수님 예시) | 지도학습 | 기준선 |
| B | LSTM (10주차에 배움) | 지도학습 | A vs B = **구조** 비교 |
| C | LSTM 인코더 | **JEPA 자기지도 사전학습** → 지도학습 미세조정 | B vs C = **학습 방식** 비교 |

### 가설 (보고서에 먼저 쓰고 결과로 검증)
1. 동작은 순서가 중요한 데이터이므로, 프레임을 순서대로 읽는 LSTM이 한 줄로 펴는 MLP보다 정확도가 높을 것이다.
2. 라벨 영상 수를 줄이면(클래스당 10 → 5 → 3개) 성능이 떨어질 것이다.
3. 라벨 없는 영상으로 JEPA 사전학습을 하면, 라벨이 적을 때 성능이 덜 떨어질 것이다.

### 단계별 할 일
**0. 데이터**
- 동작 3개: **태권도 발차기 = 돌려차기 / 앞차기 / 회오리(점프) 발차기** (2026-11-25 결정, MotionPostProcessing 과제와 같은 영상 사용)
  후보 영상: MotionPostProcessing 저장소 `results/video_search/*.md`
- 폴더: `data/raw_videos/<동작>/*.mp4` (학습·검증용, 동작당 5개 이상, 여유 있으면 8~10개), `data/test_videos/<동작>/*.mp4` (테스트 전용, 동작당 약 3개, 학습에 절대 사용 금지)
- 로컬 mp4 폴더를 한 번에 처리해서 `data/raw_keypoints/<동작>/`, `data/test_keypoints/<동작>/`에 저장하는 p1 버전 만들기
- 사람이 안 잡힌 프레임 처리 방법도 확인 (현재 코드는 그냥 건너뜀)

**A. MLP**
- p3 클래스 수 버그 수정, 테스트 영상 정확도 측정
- 테스트 영상 위에 예측 동작 이름과 확률을 써서 mp4로 저장하는 스크립트 (= 시연 영상)
- 혼동 행렬, 성공·실패 사례 저장

**B. LSTM**
- p3에서 모델 부분만 LSTM으로 교체 (입력 (배치, 30, 99) → LSTM → 마지막 은닉 상태 → Linear)
- A와 같은 설정으로 학습·비교
- 가설 2: 라벨 영상 수를 10/5/3개로 줄여 A·B 다시 실행

**C. JEPA (확장, A·B 완료 후)**
- 사전학습 데이터: 유튜브의 같은 종류 동작/운동 영상에서 관절 좌표만 추출 (라벨 불필요)
- 방식: 시퀀스 일부(예: 뒤쪽 프레임)를 가리고, 보이는 부분의 표현으로 가려진 부분의 **표현(특징)**을 예측. 좌표값 자체를 복원하는 게 아님.
- 표현 붕괴 방지는 LeJEPA의 SIGReg 방식처럼 단순한 방법 우선
- 가능하면 "좋은 뷰" 실험: 같은 동작을 폰 두 대로 두 각도에서 동시에 찍은 쌍을 같은 표현으로 맞추기
- 사전학습한 LSTM 인코더 + 분류기를 내 라벨 데이터로 미세조정 → B와 비교 (가설 2·3)

## 참고 논문 (보고서 관련 연구)
- Balestriero & LeCun, "Proving and Improving the Platonic Representation Hypothesis with JEPAs", arXiv 2610.39302 — "좋은 뷰"로 학습한 JEPA는 같은 표현에 도달한다는 이론. 프로젝트 동기.
- Balestriero & LeCun, "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics", arXiv 2511.08544 — 단순한 JEPA 학습 방법(SIGReg). C단계 구현 참고.
- "V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning", arXiv 2603.14482 (Meta FAIR) — 영상 JEPA, 코드·가중치 공개. 여유 있으면 영상 특징 비교용.
- "Exploring Adaptive Masked Reconstruction for Self-Supervised Skeleton-Based Action Recognition", arXiv 2606.11450 — 관절 좌표 복원 방식 사전학습. JEPA와 대비되는 방식.
- "Foundation Model for Skeleton-Based Human Action Understanding" (USDRL), arXiv 2508.12586 — 관절 기반 자기지도 사전학습 파운데이션 모델.

## 아직 정해지지 않은 것
- 정확한 날짜 (13·14·15주차가 달력상 언제인지 확인 후 여기 적기)
