# 파이널 프로젝트: 영상 기반 사람 동작 인식 (태권도 발차기 3종)

유튜브 영상에서 MediaPipe로 3D 관절 33개를 뽑고, 30프레임 윈도우로 잘라 PyTorch 분류기(1D-CNN)로 앞차기·돌려차기·회오리 발차기를 구분한다. 학습에는 동작 생성 모델 Kimodo로 만든 합성 발차기를 더했다.

- 보고서: [`docs/report_draft.md`](docs/report_draft.md)
- 실험 기록: `docs/experiment_log.md`, 풀어 온 과정: `docs/process.md`
- 전체 명령과 폴더 구조: [`docs/reproduce.md`](docs/reproduce.md)

## 결과
평가: 채널(사람) 단위 5겹 교차검증, 발차기 윈도우 balanced accuracy(우연 0.33), 겹 배정 3가지 × 시드 3 = 9번 평균. test는 학습에 안 쓴 채널의 영상 8개다.

| 모델 | 교차검증 | test 발차기 BA | test 영상 |
|---|---|---|---|
| 베이스라인 MLP (제공 모델) | 0.380 ± 0.022 | 0.559 | 3 / 8 |
| 1D-CNN | 0.447 ± 0.026 | 0.557 | 3 / 8 |
| **최종**: 1D-CNN + Kimodo 합성 | 0.504 ± 0.034 | 0.566 | 4 / 8 |

추가 실험 (최종 모델은 그대로, 보고서 5.7·5.8): 정답이 있는 AIST++ 30시퀀스로 재 보니 관절 위치 오차는 MediaPipe 126mm, 내 후처리 129mm, GVHMR 85mm였다. GVHMR 좌표로 분류기를 다시 학습하면 MLP는 +0.079 올랐지만 1D-CNN 계열은 +0.03 정도였다.

## 빠르게 재현하기
키포인트(`data/*_keypoints`)와 Kimodo 생성 결과(`data/kimodo_raw`)가 저장소에 있어서 영상 없이 아래부터 돌리면 된다.

```bash
pip install -r requirements.txt     # Python 3.10~3.11, mediapipe 0.10.21, torch
cd scripts
python s2_build_dataset.py --source raw
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise

# 교차검증 (9번 학습, CPU 약 15분씩) → results/cv/
python s6_cv.py --tag R0_mlp_raw   --model mlp --dataset dataset --fold-repeats 3 --save-preds
python s6_cv.py --tag R7_cnn_raw   --model cnn --dataset dataset --fold-repeats 3 --save-preds
python s6_cv.py --tag K1_synth_all --model cnn --dataset dataset --fold-repeats 3 --save-preds --synth synth_keypoints

# 최종 모델 학습 + test 평가 → checkpoints/, results/final/
python s7_final.py --tag final_cnn_raw_kimodo --model cnn --dataset dataset --synth synth_keypoints
```
- 데모 영상(예측 라벨을 영상 위에 표시)은 test 영상이 있어야 해서 `s0_download_sources.py`로 영상을 받은 뒤 `s8_demo_overlay.py --tag final_cnn_raw_kimodo`.
- 같은 시드라도 GPU·라이브러리 버전이 다르면 숫자가 0.03~0.05 달라질 수 있다 (보고서 5.8, 7장). 위 숫자는 리눅스 CPU에서 낸 것이다.

## 폴더
```
provided/      교수님 제공 코드 원본 (수정하지 않음)
sources.csv    영상 주소·구간·채널·클래스·용도 (원본 영상은 올리지 않음)
scripts/       s0~s23 (번호 순서가 실행 순서. s22 하이브리드, s23 프라이어 채우기는 추가 실험), k0~k2 (Kimodo), models.py, common.py
data/          키포인트와 Kimodo 결과 (영상과 중간 데이터셋은 git에 없음)
checkpoints/   최종 모델 (final_*)
results/       cv/ 교차검증, final/ test, figures/ 보고서 그림, capture/ 캡처 정확도
colab/         Kimodo, GVHMR을 GPU에서 돌리는 노트북
docs/          보고서, 실험 기록, 재현 명령
```

## 외부 데이터·모델 출처
- AIST++ 3D 관절 좌표와 카메라 파라미터: Li, Yang, Ross, Kanazawa, "AI Choreographer: Music Conditioned 3D Dance Generation with AIST++", ICCV 2021. 주석은 Google LLC, CC BY 4.0 (https://google.github.io/aistplusplus_dataset/). `data/aist_gt/`는 그중 30시퀀스의 3D 관절 좌표와 c01 카메라 파라미터만 골라 npz로 바꾼 것이다.
- 영상: AIST Dance Video Database (Tsuchida, Fukayama, Hamasaki, Goto, ISMIR 2019, https://aistdancedb.ongaaccel.jp). 연구용으로 받아 MediaPipe 추출에만 썼고 저장소에는 올리지 않았다. `data/aist_keypoints/`는 그 영상에서 내가 뽑은 관절 좌표다.
- GVHMR: Shen 등, "World-Grounded Human Motion Recovery via Gravity-View Coordinates", SIGGRAPH Asia 2024 (https://github.com/zju3dv/GVHMR, 교육·연구·비영리용). 몸 모델 SMPL, SMPL-X는 각 사이트에 가입해 직접 받아야 하고 재배포할 수 없어서 저장소에 올리지 않는다. 저장소에는 GVHMR이 낸 관절 좌표만 둔다.
