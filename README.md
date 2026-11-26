# 파이널 프로젝트: 영상 기반 사람 동작 인식 (태권도 발차기 3종)

유튜브 영상(mp4) → MediaPipe BlazePose 3D 관절 33개 → 후처리 → 30프레임 윈도우 → PyTorch 분류기 → 처음 보는 영상에 예측 결과 표시

- 클래스: `front_kick`(앞차기) / `roundhouse_kick`(돌려차기) / `tornado_kick`(회오리 발차기)
- 데이터: 유튜브 튜토리얼·시범 영상만 사용 (직접 촬영 없음). 영상 출처와 사용 구간은 `sources.csv`, 원본 영상은 올리지 않고 키포인트만 올림
- 평가: 채널(사람) 단위 5-fold 교차검증의 balanced accuracy, 시드 3개(42/43/44) 평균±편차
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
  models.py                 ActionMLP(제공 모델과 동일) / ActionLSTM
  s3_train.py               학습 + test 평가 (제공 p3 + 클래스 수 버그 수정, LSTM, mps)
  s6_cv.py                  채널 단위 교차검증 (주 평가)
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
python s1_extract_keypoints.py     # 영상 → 관절 좌표
python s1b_postprocess.py          # 후처리 입력 만들기
python s2_build_dataset.py --source raw
python s2_build_dataset.py --source ours
python s6_cv.py --tag baseline --model mlp --dataset dataset_ours   # 교차검증 → results/cv/
python s4_demo_video.py --all-test --tag <tag>                     # 시연 영상
```
