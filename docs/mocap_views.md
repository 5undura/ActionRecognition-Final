# 카메라 각도와 여러 시점 합치기: AIST++ 카메라 9대

이 문서에만 기록한다. 보고서, README, 재현 문서, 다른 기록 문서와 기존 `mocap_*.md`는 건드리지 않는다. 분류기와 최종 모델은 이 실험과 관계없다.

## 계획 (실행 전에 적음, 2026-12-04)

### 목적
1. 카메라 각도(사람 정면 기준)에 따라 MediaPipe, GVHMR, GEM-X의 추정 정확도가 얼마나 달라지는지 잰다.
2. 카메라 여러 대의 단일 시점 추정(GEM-X)을 알려진 카메라 위치로 합치면 얼마나 좋아지는지, 같은 카메라로 MediaPipe 2D를 삼각측량한 것과 비교해 잰다.

### 데이터
- 실험 C의 기존 30시퀀스(`data/aist_gt/subset.txt`)를 카메라 c01~c09 전부로. 카메라 파라미터는 AIST++ `cameras`(내부 K·왜곡, 외부 R·t)를 쓴다.
- 미리 한 시퀀스로 본 카메라 배치: c01(정면, 높이 1.7m), c09(정면, 낮은 1.0m), c02·c08(약 ±45°), c03·c07(약 ±90°, 측면), c04·c05·c06(뒤쪽 130~180°). 각도는 정답에서 구한 사람 정면 방향과 사람→카메라 방향 사이의 수평 각도이고, 춤추며 돌기 때문에 프레임마다 다르다.
- 영상은 s16과 같은 방식(원본 짝수 프레임, 30fps)으로 쓴다. MediaPipe 키포인트는 s16의 `extract`(model_complexity 2) 그대로 카메라마다 `data/aist_keypoints_views/c0X/fps30`에 저장한다. c01은 실험 C 파일(`data/aist_keypoints/fps30`)을, c02는 실험 D에서 같은 함수로 뽑은 로컬 파일(`data/aist_keypoints_c02/fps30`, 저장소에 없음)을 그 폴더로 복사해 쓰고 다시 뽑지 않는다.
- 추정기: GEM-X(`colab/gemx_batch.py`, 고정 카메라)와 GVHMR(`colab/gvhmr_batch.py`, 고정 카메라). 둘 다 고치지 않고 그대로 부른다. c01은 실험 C·GEM-X 실험에서 같은 설정으로 만든 `data/gvhmr_out/aist`, `data/gemx_out/aist`를 그대로 쓰고, c02~c09의 240개 영상을 새로 돌려 `data/gvhmr_out/aist_views/c0X`, `data/gemx_out/aist_views/c0X`에 저장한다. 이미 있는 결과는 건너뛰므로 끊겨도 이어서 할 수 있다.

### 지표 (카메라마다, s17과 같은 정의)
- 정답을 그 카메라 좌표로 옮겨(그 카메라의 R·t) 평가한다. 평가 프레임은 그 카메라의 MediaPipe가 검출한 프레임.
- MPJPE, PA-MPJPE(몸통·팔다리 12관절, 엉덩이 중심), 무릎·팔꿈치 각도 오차, 가속도 오차: MediaPipe는 원본(raw), GVHMR·GEM-X는 s18·s28로 바꾼 33관절을 s17의 `evaluate_sequence`에 넣어 구한다.
- 골반 높이 RMSE: MediaPipe는 후처리(full), 추정기는 세계 좌표 그대로(G0), 높이 복원 Ga2(none), Ga2에 규칙 (c) 적용. 높이 복원은 s22 `evaluate`와 s26 `height_with_rule`(s32의 `eval_estimator`)을 그대로 쓴다.
- 각도: 프레임마다 사람 정면 방향(정답의 왼쪽 엉덩이 − 오른쪽 엉덩이와 위쪽의 외적, 수평)과 사람 골반→카메라 중심(−Rᵀt) 방향의 수평 각도의 절댓값(0~180°). 구간: 정면 0~30°, 사선 30~60°, 측면 60~120°, 뒤 120~180°. 프레임별 MPJPE를 이 구간으로 나눠 평균한다.

### 가설과 판단 기준
짝 차이는 모두 시퀀스 단위 부트스트랩 95% 구간(1만 번, 시드 0, s17의 `paired`).
- H1 측면에서 오차가 커진다: 시퀀스마다 모든 카메라의 측면 구간 프레임 평균 MPJPE와 정면 구간 프레임 평균 MPJPE를 구해, 측면 − 정면의 구간 하한이 0보다 크면 맞다. MediaPipe, GVHMR, GEM-X 각각 판단한다. 깊이를 못 보는 MediaPipe에서 차이가 가장 클 것으로 예상한다. 뒤 − 정면도 같은 방법으로 적는다(판단은 측면만).
- H2 GEM-X가 모든 각도에서 GVHMR보다 낫다: 카메라 9대 각각에서 GEM-X − GVHMR MPJPE의 구간 상한이 0보다 작으면 그 카메라에서 맞다. 9대 모두 맞으면 H2가 맞다.
- H3 여러 대를 합치면 좋아진다(GEM-X 단순 평균): 조합 크기 k = 1, 2, 3, 5, 9의 평균 MPJPE가 k가 커질수록 줄어들고, c01+c02 두 대 합친 것 − c01 단일의 구간 상한이 0보다 작으면 맞다.
- H4 2D 신뢰도로 가중하면 단순 평균보다 낫다: k = 9와 c01+c02에서 가중 − 단순의 구간 상한이 0보다 작으면 맞다.
- H5 많은 시점에서는 삼각측량이 이긴다: c01+c02에서는 GEM-X 합치기가 MediaPipe 2뷰 삼각측량(실험 D 68.0mm)보다 낫고(GEM-X − DLT 상한 < 0), k = 9에서는 MediaPipe 삼각측량이 GEM-X 합치기보다 낫다(DLT − GEM-X 상한 < 0)고 예상한다. 정답 자체가 이 9대 카메라의 2D 점을 삼각측량해 만든 것이라 삼각측량에 유리할 수 있다는 점을 같이 적는다.
- 높이(Ga2, 규칙 c)는 카메라별 숫자만 적고 판단하지 않는다.

### 여러 시점 합치기 (계획에 넣음)
- GEM-X 카메라 좌표 관절(`joints_incam`, s28로 MediaPipe 33관절로 바꾼 것)을 그 카메라의 외부 파라미터로 AIST 세계 좌표로 옮긴다(X_world = Rᵀ(100·X_cam − t), cm). 깊이 추정이 시점마다 달라 위치가 어긋나므로 시점마다 골반 중심을 빼고(엉덩이 중심 기준) 합친다. 평가는 c01 카메라 좌표로 다시 옮겨 s20의 `measure`(s17과 같은 지표, c01 MediaPipe가 검출한 프레임)로 한다. 그래서 k = 1(c01)은 GEM-X 단일 c01과 같은 숫자(62.6mm 근처)가 나와야 하고, 이것으로 좌표 변환을 확인한다.
- (a) 단순 평균: 시점마다 같은 가중치. (b) 가중 평균: 관절마다 그 시점 MediaPipe 2D의 visibility를 가중치로 쓴다(그 시점에서 검출이 안 된 프레임은 0, 모든 시점이 0이면 단순 평균).
- MediaPipe 삼각측량: 같은 조합의 MediaPipe 2D(왜곡 보정)를 visibility로 가중한 DLT로 삼각측량한다(s20의 `triangulate`를 N대로 늘린 것). 두 대 이상에서 검출된 점만 쓰고, 나머지 프레임은 실험 D처럼 c01 원본으로 채운다. c01+c02가 실험 D의 68.0mm와 같은지 확인한다.
- 조합 고르는 규칙(미리 고정): k마다 c01을 포함하는 모든 조합을 쓰고 평균을 낸다. k = 2는 8개, k = 3은 28개, k = 5는 70개, k = 9는 1개. 각 k에서 가장 좋은 조합과 나쁜 조합도 적는다. c01+c02는 실험 D와 비교하려고 따로 적는다.
- 비교 기준: GEM-X c01 단일(62.6mm), MediaPipe 2뷰 삼각측량(68.0mm, `results/capture/depth_probe.json`).

### 만드는 것
- `scripts/s40_fetch_views.py`: s16을 감싸 c02~c09 영상을 `data/gt_aist/videos_views/c0X/`에 받고(저장소에 안 올림), MediaPipe를 프로세스 여러 개로 뽑는다.
- `scripts/s40_run_views.py`: gemx_batch.py와 gvhmr_batch.py를 카메라마다 부르는 감싸기. 두 추정기를 동시에 돌린다(GEM-X 피크 4.3GB, VRAM 32GB 안).
- `scripts/s40_view_eval.py`: 카메라별 평가, 각도 표, 그림(`results/figures/capture_views.png`), 여러 시점 합치기. 결과 `results/capture/views.json`, `views.md`.
- s16, s17, s18, s20, s22, s26, s28, s32와 두 batch 스크립트는 고치지 않고 불러 쓴다.

### 기록과 정리
- GPU 이름, torch 버전, 추정기별 처리 시간과 피크 VRAM을 적는다.
- MediaPipe 키포인트는 커밋한다(`git add -f`). 추정기 출력은 카메라별로 150MB를 넘으면 관절 좌표만 올리고 전체는 드라이브 MoCap/gvhmr_out, MoCap/gemx_out 아래 같은 구조로 올린다.
- 평가는 한 번만 하고, 평가가 끝날 때까지 git을 쓰지 않는다. 실패한 영상은 빼고 이유를 적는다.
- 끝나면 AIST 영상, SMPL 파일, 임시 폴더를 지운다.

## 진행 기록

### 1. 영상과 스크립트
- `scripts/s40_fetch_views.py --download`로 c02~c09 영상 240개(3.4GB)를 `data/gt_aist/videos_views/c0X`에 받았다(21:15~21:27). 받지 못한 영상은 없었다.
- `scripts/s40_run_views.py`로 GEM-X와 GVHMR을 동시에 돌리기 시작했고(21:28), 같은 때 `s40_fetch_views.py --extract --workers 6`으로 MediaPipe를 뽑기 시작했다. 같은 컴퓨터에서 다른 작업(3DGS)도 돌고 있어서 처리 시간은 혼자 돌릴 때보다 길게 나올 수 있다.
- 평가 스크립트 `scripts/s40_view_eval.py`는 새 카메라 결과를 보기 전에 커밋했다. 그 전에 c01만, 3시퀀스로 시험해 이미 아는 숫자와 맞는지 확인했다. MediaPipe MPJPE(117.03 등), GVHMR MPJPE와 골반 높이, MediaPipe 후처리 골반 높이, GEM-X MPJPE(54.43)가 실험 C·GEM-X 실험의 시퀀스별 값과 소수 둘째 자리까지 같았고, 합치기 k = 1(c01)이 GEM-X 단일과 같았으며, c01+c02 MediaPipe 삼각측량이 실험 D의 시퀀스 값(43.12mm)과 같았다.
