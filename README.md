# 파이널 프로젝트: 영상 기반 사람 동작 인식

영상(mp4) → MediaPipe BlazePose 3D 관절 33개 → 30프레임 윈도우 → PyTorch 분류기(MLP / LSTM) → 처음 보는 영상에 예측 결과 표시

계획과 가설은 [CLAUDE.md](CLAUDE.md)에 있다.

## 폴더 구조
```
provided/              교수님 제공 코드 원본 (수정하지 않음)
scripts/
  common.py            공통 함수: npz 읽기, 빠진 프레임 처리, 30프레임 윈도우 자르기
  s1_extract_keypoints.py   영상 폴더 → 관절 좌표 npz        (제공 p1의 로컬 영상 버전)
  s2_build_dataset.py       npz → train/val/test 데이터셋     (제공 p2 + test셋, 공백 처리)
  models.py                 ActionMLP(제공 모델과 동일) / ActionLSTM
  s3_train.py               학습 + test 평가 + 결과 저장       (제공 p3 + 버그 수정, LSTM, mps)
  s4_demo_video.py          영상 위에 예측 동작·확률 표시 → mp4 (필수 시연 영상)
data/                  (git에 안 올림)
  raw_videos/<동작>/*.mp4     학습·검증용 영상 (동작당 ~12개)
  test_videos/<동작>/*.mp4    테스트 전용 영상 (동작당 ~3개, 학습에 절대 사용 금지)
  raw_keypoints/, test_keypoints/, dataset/   ← 스크립트가 만듦
results/               실험 결과 (보고서용)
checkpoints/           학습된 모델
```

## 실행 순서
```bash
cd scripts
PY=../../.venv/bin/python   # AI_ML_UnityProject/.venv

$PY s1_extract_keypoints.py                 # 1. 영상 → 관절 좌표
$PY s2_build_dataset.py                     # 2. 데이터셋 만들기
$PY s3_train.py --model mlp                 # 3-A. MLP
$PY s3_train.py --model lstm                # 3-B. LSTM
$PY s3_train.py --model lstm --train-videos 3   # 가설 2: 라벨 영상 수 줄이기 (10/5/3)
$PY s4_demo_video.py --all-test --tag lstm_vall_s42   # 4. 시연 영상
```

## 영상 찍을 때 팁
- 동작 폴더 이름(영어)이 곧 클래스 이름이 된다. 예: `squat`, `jumping_jack`, `lunge`
- 전신이 화면에 다 나오게, 한 영상에 한 동작만
- 영상마다 조금씩 다르게: 각도, 옷, 배경, 속도, 거리 → 일반화에 중요
- 테스트 영상은 학습 영상과 **다른 날/다른 장소**에서 찍으면 더 의미 있는 평가가 됨

## 실행 순서 (실제 데이터)
```bash
cd scripts
python s0_download_sources.py      # (맥북) sources.csv의 유튜브 구간 → data/raw_videos, data/test_videos
python s1_extract_keypoints.py     # 영상 → 관절 좌표 (3D + 2D)
python s1b_postprocess.py          # 제공 후처리 / 내 후처리 입력 만들기
python s2_build_dataset.py --source raw && python s2_build_dataset.py --source provided && python s2_build_dataset.py --source ours
python s5_experiments.py           # E1~E4, 시드 3개 → results/experiments.md
```

## 진행 상황 (자세한 건 `docs/progress.md`)
- [x] 파이프라인 코드 (s1~s4), 가짜 데이터로 동작 확인
- [x] 동작 3개 확정: 태권도 앞차기 / 돌려차기 / 회오리 발차기 → 13주차 계획 초안 `docs/plan_week13.md`
- [ ] 영상 수집 (클래스당 5개 이상 + 테스트)
- [ ] 실험 A (MLP) / B (LSTM) / 가설 2
- [ ] 실험 C (JEPA)
- [ ] 시연 영상, 보고서
