# 공중 판정 규칙 (c)의 점프 기준 확인: 체공이 있는 새 AIST++ 20시퀀스

이 문서에만 기록한다. 보고서와 다른 기록 문서(`report_draft.md`, `experiment_log.md`, `process.md`, `progress.md`, 기존 `mocap_*.md`)는 건드리지 않는다. 분류기, 최종 모델, test/test2는 이 실험과 관계없다.

## 계획 (실행 전에 적음, 2026-12-04)

### 왜 하는가
`docs/mocap_flight_confirm.md`에서 규칙 (c)는 새 30시퀀스로 골반 높이 기준(c − none 상한 +0.2cm 이하)을 두 추정기 모두 통과했다. 하지만 정답에 점프가 있는 시퀀스가 6개뿐이어서, 미리 정한 대로 점프 기준(c − N 상한 < 0)은 숫자만 적고 판단을 보류했다. 이번에는 체공이 있는 시퀀스만 새로 골라 점프 기준만 판단한다.

### 규칙과 판단 기준 (지난 문서와 같음)
- 규칙: none(지금 높이 복원), c(주 규칙, 세계 좌표의 가장 낮은 발 점이 5cm 이상 올라가야 공중, s26의 `RISE_3D` 그대로), N(공중 판정 끔). s26의 `height_with_rule`을 s22 `evaluate`의 Ga2 자리에 끼우는 방법도 같다.
- 판단 (추정기마다, GVHMR과 GEM-X): 정답 체공 구간마다 |추정 골반 상승 − 정답 상승|을 구해 시퀀스마다 평균을 내고, 시퀀스 짝 차이 c − N의 부트스트랩 95% 구간(시퀀스 단위 1만 번, 시드 0, s17의 `paired`) 상한이 0 아래이면 "N보다 좋다", 아니면 "확인 안 됨".
- 점프가 있는 시퀀스가 10개 이상일 때만 판단한다. 10개보다 적으면 다시 보류한다.
- 같이 적는 것: 점프 오차 시퀀스 평균·전체·치우침, 공중 프레임 재현율·정밀도, 골반 높이 RMSE (none / c / N 모두). 골반 높이 기준은 이번에 판단하지 않고 숫자만 적는다.
- 기준값(5cm, 10개, 상한 < 0)은 결과를 보고 바꾸지 않는다. 평가는 한 번만 한다.

### 새 시퀀스 고르는 규칙
- 후보: AIST++ 주석(`keypoints3d`)이 있는 시퀀스에서 `ignore_list.txt`, 기존 30시퀀스(`data/aist_gt/subset.txt`), 지난번 새 30시퀀스(`data/aist_gt_new/subset.txt`)를 빼고, 정답 3600프레임(60초)을 넘는 것도 뺀다.
- 그중 정답에 체공 구간이 있는 것만 둔다. 체공 판정은 s32(그 안의 s17 `gt_signals`와 s22 `evaluate`)와 같은 정의다. 가장 낮은 발목과 가장 낮은 손목이 모두 서 있을 때 발목 높이(시퀀스 10% 분위수)보다 10cm 넘게 높은 프레임을 공중으로 보고, 30fps(정답 두 프레임마다 하나)로 바꾼 뒤 3프레임(0.1초) 이상 이어지고 시퀀스 처음이나 끝에 닿지 않는 구간이 하나라도 있으면 후보다. 정답만 보고 정하고 영상이나 추정기 결과는 보지 않는다.
- 개수: 20개. 열 장르에 2개씩 나눈다. 후보가 2개보다 적은 장르는 있는 만큼만 넣고, 남은 자리는 장르 이름순으로 돌면서 후보가 남은 장르에 하나씩 더 준다.
- 장르마다 후보(sBM, sFM 섞어서)를 이름순으로 놓고 s16의 `pick_evenly`로 고른다. 손으로 고르지 않는다. 카메라는 정면 c01.
- 고르는 코드는 `scripts/s33_pick_aist_jump.py`. 목록을 `data/aist_gt_jump/subset.txt`로 먼저 커밋한 뒤 영상을 받는다.

### 데이터와 실행
- s16의 `--subset-file`, `--gt-name aist_gt_jump`, `--kp-name aist_keypoints_jump`, `--video-dir`(기존 영상과 섞이지 않게 `data/gt_aist/videos_jump`)로 정답 부분집합과 MediaPipe 키포인트(fps30)를 만든다.
- GVHMR(`colab/gvhmr_batch.py`, 고정 카메라)은 `data/gvhmr_out/aist_jump`, GEM-X(`colab/gemx_batch.py`, 고치지 않고 그대로 씀)는 `data/gemx_out/aist_jump`.
- 평가: `scripts/s33_jump_confirm.py`가 s32의 함수(`eval_estimator`, `summarize`, `gemx_mp33_dir`)를 불러 새 폴더로 돌린다. 판단 기준만 이 문서대로(점프 기준, 10개) 바꾼다. s32는 고치지 않는다. 결과는 `results/capture/jump_confirm.json`, `jump_confirm.md`.
- 지난번에 평가 도중 `git pull --rebase`가 출력 파일을 다시 써서 평가가 멈춘 일이 있었으므로, 평가가 끝날 때까지 git을 쓰지 않는다.
- 영상이 없거나 추정기가 실패한 시퀀스는 빼고 이유를 적는다. 다른 시퀀스로 채우지 않는다.
