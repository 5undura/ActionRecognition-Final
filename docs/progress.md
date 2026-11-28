# 진행 상황

마지막 갱신: 2026-11-28. 보고서 초안은 `docs/report_draft.md`. 실험 숫자는 `docs/experiment_log.md`, 문제를 어떻게 풀어 왔는지는 `docs/process.md`에 정리했다.

## 일정
| 시점 | 할 일 | 상태 |
|---|---|---|
| 14주차 전 | 계획서 제출: 클래스 3개, 이유 한 문단, 데이터 수집 계획 | 작성 완료 (`docs/plan_week13.md`), 제출 남음 |
| 14주차 | 데이터 수집 완료, 베이스라인 MLP 정확도 제출 | 데이터 수집 완료. 제출할 숫자는 아래 |
| 15주차 주말 | 최종 제출: 보고서, GitHub(Public), 데모 영상(1~3분) | 실험·초안 완료, 데모 영상·최종 보고서·Public 전환 남음 |
| 16주차 수·목·금 | 개인 서술형 평가 (보고서 전체 범위) | |

14주차에 낼 베이스라인 숫자 (제공 MLP + 원본 좌표, 학습·검증 18영상, 채널 단위 5겹 교차검증, 겹 배정 3가지 × 시드 3):
- 전체 윈도우 balanced accuracy 0.369 ± 0.023 (우연 수준 0.33)
- 발차기 윈도우 balanced accuracy 0.380 ± 0.022
- 영상 단위 정확도 0.519

## 데이터
- 유튜브 영상 29구간 (`sources.csv`). 그중 3개는 화면에 두 사람 이상이 나와서 뺐다 (use=no, 이유 기록)
- 사용 중: 학습·검증 앞차기 6, 돌려차기 5, 회오리 7 / 테스트 앞차기 3, 돌려차기 3, 회오리 2
- 테스트는 모두 학습에 안 쓴 채널이고, 다른 무술 스타일이 섞여 있다 (앞차기: 가라테·무에타이, 돌려차기: 무에타이, 회오리: 우슈)
- 합성: Kimodo로 만든 발차기 60개 (`data/kimodo_raw`), 변환 후 180클립 (`data/synth_keypoints`, k2로 다시 만들 수 있음)

## 지금 기준 모델 (18영상 고정)
1D-CNN + 원본 좌표 + Kimodo 합성 동작(세 클래스). 교차검증 발차기 윈도우 balanced accuracy 0.504 ± 0.034 (겹 배정 3 × 시드 3). 베이스라인 MLP 0.380, 합성 없는 CNN 0.447.
실행: `python s6_cv.py --tag <이름> --model cnn --dataset dataset --fold-repeats 3 --synth synth_keypoints`
최종 모델: `python s7_final.py --tag final_cnn_raw_kimodo --model cnn --dataset dataset --synth synth_keypoints`

## 남은 일
1. 계획서 제출, 14주차 베이스라인 숫자 제출
2. 데모 영상 (맥북): `git fetch origin && git reset --hard origin/main` 후 `cd scripts && python s8_demo_overlay.py --tag final_cnn_raw_kimodo` → `results/final/final_cnn_raw_kimodo/demo.mp4` (git에 올리지 않음). 확인할 것: 1~3분, 모든 클래스, 틀리는 장면(돌려차기 → 회오리)
3. 최종 보고서: `docs/report_draft.md`를 바탕으로 제출 양식에 맞춰 정리. 그림은 `results/figures/` (chain, curves, confusion, leg, timeline, kimodo_examples)
4. 제출 전: 원본 영상이 커밋되지 않았는지 확인, 레포 Public 전환, `claude/...` 작업 브랜치 정리 여부 결정

## test2 (새 test, 맥북에서 받기)
모델을 확정한 뒤 한 번만 평가할 새 영상 3개를 `sources.csv`에 split=test2로 적어 두었다 (앞차기 1, 돌려차기 2, 채널 겹침 없음). 맥북에서:
```
cd ~/ActionRecognition-Final
git pull
source ~/MotionPostProcessing/.venv/bin/activate
cd scripts
python s0_download_sources.py
python s1_extract_keypoints.py --only test2
cd ..
git add -f data/test2_keypoints
git commit -m "test2 keypoints"
git pull --rebase
git push
```
평가 완료 (2026-11-28, 한 번만): 베이스라인 MLP 1/3, 1D-CNN 1/3, 최종 모델(1D-CNN + Kimodo) 2/3. 새 앞차기 영상은 최종 모델만 맞혔다. 영상 파일(`data/test2_videos`)은 올리지 않는다.

## test 결과 (결정에 쓰지 않음, 모두 5번 평가: 미리 정한 비교 2번 + 사후 확인 3번)
| 모델 | test 발차기 BA | 3모델 평균 판정 |
|---|---|---|
| 베이스라인 MLP | 0.559 ± 0.045 | 3 / 8 |
| 1D-CNN | 0.557 ± 0.058 | 3 / 8 |
| 1D-CNN + Kimodo (최종, 사후) | 0.566 ± 0.033 | 4 / 8 |

## 결정 기록
- 11-25 주제: 골프나 복싱 경기 영상은 컷 전환이 잦고 사람이 여럿 나와서 뺐다. 점프가 들어간 태권도 발차기로 정했다 (모션 후처리 과제와 영상 공유)
- 11-26 영상 수: 13주차 강의에서 클래스당 최소 10개가 5개로 바뀜
- 11-26 영상 선택: 유튜브 미리보기로 106개를 검사해서 24개를 골랐다. 긴 튜토리얼은 최대 90초만 잘라 썼다 (영상 하나가 클래스를 차지하지 않게). 540 발차기는 회오리(360)의 변형이라 같은 클래스에 넣었다
- 11-26 직접 촬영은 하지 않기로 함. 대신 테스트는 학습과 다른 채널 영상만 쓴다
- 11-27 평가 방법 변경: 고정 test 윈도우 정확도에서 채널 단위 교차검증 balanced accuracy로 (`docs/evaluation_change.md`)
- 11-27 두 사람 이상 나오는 영상 3개 제외, 한 사람만 나오는 영상 5개 추가
- 11-27 평가 방식 재정비: 발차기 윈도우 기준 balanced accuracy, 겹 배정 3가지 × 시드 3 (R 실험부터)
- 11-27 모델 MLP → 1D-CNN 채택 (0.380 → 0.447), 학습 과정 6가지는 효과 없음
- 11-27 Kimodo 합성 데이터 채택 (0.447 → 0.504). 속도 증강, 좌우 뒤바뀜 보정은 미채택
- 11-28 보고서 초안 작성, 검토를 받아 숫자 대조·표현 수정. LSTM 재평가, 학습 곡선·타임라인 그림 추가
