# 파이널 프로젝트: 영상 기반 사람 동작 인식 (태권도 발차기 3종)

유튜브 영상에서 MediaPipe로 3D 관절 33개를 뽑고, 30프레임 윈도우로 잘라 PyTorch 분류기(1D-CNN)로 앞차기·돌려차기·돌개차기를 구분한다. 학습에는 동작 생성 모델 Kimodo로 만든 합성 발차기를 더했다. 최종 모델은 1D-CNN + Kimodo 합성(시드 3개의 확률 평균)이다.

## 문서 안내
1. 보고서: [`docs/report_draft.md`](docs/report_draft.md) (먼저 읽을 것. 1~5장 분류, 6장 캡처 추가 연구)
2. 풀어 온 과정: `docs/process.md` (무엇을 왜 바꿨는지 순서대로)
3. 실험 기록: `docs/experiment_log.md` (12/9 데이터셋 변경 전의 기록과 6장 캡처 실험 계획. 지금 분류 숫자의 출처는 `results/cv/*_compare.md`와 `results/final/<tag>/metrics.json`)
4. 재현 명령과 폴더 구조: [`docs/reproduce.md`](docs/reproduce.md)
5. 캡처 실험의 자세한 기록: `docs/mocap/` 폴더

## 실행 방법
키포인트(`data/raw_keypoints`, `data/test_keypoints`), Kimodo 생성 결과(`data/kimodo_raw`), 학습된 최종 모델(`checkpoints/final_*`)이 저장소에 있어서 영상 없이 아래를 그대로 돌리면 된다. 명령은 모두 `scripts/` 폴더에서 실행한다.

### 1. Python 버전과 설치
Python 3.11 (리눅스·맥 CPU에서 확인, GPU 필요 없음). 버전은 `requirements.txt`에 고정했다.
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=1
cd scripts
```
- 보고서 숫자는 CPU 스레드 1개(`OMP_NUM_THREADS=1`)로 낸 값이다. 이 설정 없이 돌리면 소수 셋째 자리가 달라질 수 있다 (예: 베이스라인 교차검증 0.378 대신 0.381).

### 2. 학습 명령
```bash
# 데이터셋 만들기: 키포인트 → 30프레임 윈도우 (간격 15), 영상 단위로 학습·검증 / test 분리 → data/dataset/
python s2_build_dataset.py --source raw
python k2_kimodo_to_mediapipe.py --src ../data/kimodo_raw --dst ../data/synth_keypoints --yaw 0 30 -30 --noise

# 교차검증 (채널 단위 5겹, 겹 배정 3 × 시드 3 = 9번 학습, CPU로 실험 하나에 약 15분) → results/cv/
python s6_cv.py --tag R0_mlp_raw   --model mlp --dataset dataset --fold-repeats 3 --save-preds                           # 베이스라인 MLP
python s6_cv.py --tag R7_cnn_raw   --model cnn --dataset dataset --fold-repeats 3 --save-preds                           # 1D-CNN
python s6_cv.py --tag K1_synth_all --model cnn --dataset dataset --fold-repeats 3 --save-preds --synth synth_keypoints  # 1D-CNN + Kimodo
# 짝 비교 표 (같은 겹 배정·시드끼리, 부트스트랩 95% 구간)
python s20_seed_compare.py --pairs R0_mlp_raw:R7_cnn_raw R7_cnn_raw:K1_synth_all R0_mlp_raw:K1_synth_all --out main_compare

# 최종 모델 학습(시드 42·43·44) + test 9영상 평가 → checkpoints/, results/final/<tag>/
python s7_final.py --tag final_mlp_raw_baseline --model mlp --dataset dataset
python s7_final.py --tag final_cnn_raw          --model cnn --dataset dataset
python s7_final.py --tag final_cnn_raw_kimodo   --model cnn --dataset dataset --synth synth_keypoints   # 최종

# 혼동 행렬 (보고서 템플릿 코드) → results/confusion_matrix.png, confusion_matrix_all.png
python s88_confusion_matrix.py
```

### 3. 데모 실행
학습된 최종 모델(`checkpoints/final_cnn_raw_kimodo_s42~44.pth`, 시드 3개)로 다시 학습하지 않고 예측한다.
```bash
# 저장소에 있는 test 키포인트로 예측 (영상 없이 됨) → 영상별 판정과 확률 출력, results/predict/<tag>/timeline/
python s89_predict.py --tag final_cnn_raw_kimodo ../data/test_keypoints/*/*.npz
# 그 예측을 뼈대 그림 위에 표시한 데모 영상 → results/predict/final_cnn_raw_kimodo/demo_skeleton.mp4
python s8_demo_overlay.py --tag final_cnn_raw_kimodo --from-predict --skeleton

# 새 영상 하나 (MediaPipe 좌표를 뽑은 뒤 예측. 정답을 알면 --actual로 맞음·틀림 표시)
python s89_predict.py --tag final_cnn_raw_kimodo 내영상.mp4 --actual front_kick
python s8_demo_overlay.py --tag final_cnn_raw_kimodo --from-predict      # 원본 영상 위에 표시
```
- 화면 위쪽은 지금 예측한 발차기와 확률(시드 3개 모델 평균), 세 클래스 확률 막대, 아래쪽은 영상 전체 판정과 맞음·틀림이다. 다리가 올라가지 않은 장면은 `Standing, not judged`로 표시하고 판정에 넣지 않는다. 30프레임 창에 들어가지 않은 프레임(사람이 안 잡혔거나 구간 끝)은 `Not judged`로 표시한다.
- `s89_predict.py`는 `sources.csv`에서 제외한 영상(`use=no`, 저장소에 키포인트만 남아 있는 VGdF)을 건너뛰어서 test 9영상만 예측한다.
- 제출한 데모 영상은 HyperFrames(HTML을 영상으로 렌더링하는 도구)로 만들었다. `s93_hyperframes_demo.py`가 소개, 처리 흐름, test 9영상(영상마다 최대 16초, 관절이 잘 잡힌 발차기가 가장 많이 들어가는 구간), 세 모델 비교 장면을 `demo_hf/`에 HTML로 쓰고, HyperFrames가 이것을 mp4로 렌더링한다. 원본 영상 버전은 `s0_download_sources.py`로 test 영상을 받은 뒤 만들고, `--skeleton`을 붙이면 영상 없이 키포인트 뼈대로 만든다. Node.js와 ffmpeg가 필요하다. 영상은 저장소에 올리지 않는다.

```bash
python s93_hyperframes_demo.py --tag final_cnn_raw_kimodo            # 원본 영상 버전 (--skeleton: 뼈대 버전)
cd ../demo_hf
npx --yes hyperframes@0.10.46 check
npx --yes hyperframes@0.10.46 render -o ../results/final/final_cnn_raw_kimodo/demo_hf.mp4
```
- HyperFrames 화면에서는 발차기 윈도우가 아닌 장면을 모두 `Not judged`로 표시한다. 아래쪽 띠는 영상 전체의 0.5초 단위 예측, 오른쪽 위는 정답이다. 예전 OpenCV 화면(`s8_demo_overlay.py`)도 남겨 두었다.

### 4. 결과 요약
평가: 채널 단위 5겹 교차검증, 발차기 윈도우 balanced accuracy(우연 0.33), 겹 배정 3가지 × 시드 3 = 9번 평균. test는 학습에 안 쓴 5개 채널의 영상 9개다. 최종 모델 결정을 기록한 뒤 세 모델을 한 번 평가했고, 보고서 3.3의 고정 분할 재현(E1~E4)도 같은 test를 썼다. 9개 중 f8G9와 RHvP는 데이터셋을 바꾸기(12/9) 전의 test에도 있었다.

| 모델 | 교차검증 | test 발차기 BA | test 영상 |
|---|---|---|---|
| 베이스라인 MLP (제공 모델) | 0.378 ± 0.034 | 0.548 | 3 / 9 |
| 1D-CNN | 0.404 ± 0.040 | 0.627 | 6 / 9 |
| 최종: 1D-CNN + Kimodo 합성 | 0.439 ± 0.036 | 0.646 | 8 / 9 |

test 영상은 시드 3개 모델의 확률을 평균해 판정한 수다. 시드마다 따로 세면 3/3/5, 6/6/6, 8/5/7개(평균 3.7, 6.0, 6.7)다.

베이스라인 → 최종의 짝 차이는 9쌍에서 +0.061 [+0.030, +0.093] (8/9, `results/cv/main_compare.md`), 시드 10개(30쌍)로 다시 재면 +0.065 [+0.053, +0.078]로 30쌍 중 29쌍에서 올랐다(`results/cv/S_compare.md`, CPU). 실습실 GPU에서 같은 30쌍은 +0.050 [+0.035, +0.066] (27/30)이었다(`results/cv/S_compare_gpu.md`). 단계별(모델, 합성)로는 채택 기준(+0.05)에 못 미쳤고, 이 결정 과정은 보고서 4.6에 있다. 남은 test 오답은 왼발로 찬 짧은 돌려차기 1개(f8G9)로, 세 모델 모두 돌개차기로 틀렸다. 혼동 행렬은 `results/confusion_matrix_all.png`.

추가 연구 (보고서 6장, 분류기 입력과 최종 모델은 그대로):
- 정답이 있는 AIST++ 30시퀀스에서 관절 위치 오차(MPJPE)는 MediaPipe 126.0mm, GVHMR 85.1mm, GEM-X 62.6mm였다. 겹치지 않는 새 30시퀀스에서도 같은 순서였다.
- 몸 모델 기반 추정기는 골반 높이가 약해서 내 후처리의 높이 복원을 붙였다 (GVHMR 6.35 → 3.53cm, GEM-X 16.32 → 2.77cm).
- 캡처 파이프라인은 COCO YOLOX 검출 + 사람 고르기·잇기, GEM-X, 높이 복원 + 공중 판정 규칙 (c) + 공중 구간 앞뒤 잇기, C1 디딤 판정 + 발 미끄러짐 보정, BVH 내보내기 순서로 정했다. 규칙 (c)는 새 시퀀스로 한 번 더 확인했다.
- 무술 영상(MADS 가라테·태극권 12시퀀스)에서도 GEM-X가 위치 오차가 가장 낮았다(107.8mm, GVHMR 135.4mm). 사람 고르기로 GEM-X가 다른 사람을 잡은 발차기 영상(20% 넘게)이 7개에서 2개로 줄었고, 발 미끄러짐은 정답의 1.5~1.6배까지 줄었다 (보고서 6.2, 6.5, 6.7).
- GVHMR 결과는 22관절 BVH로 내보냈다 (`scripts/s25_export_bvh.py`, 다시 읽었을 때 오차 최대 0.004mm).

재현 참고
- 위 숫자는 리눅스 CPU에서 스레드 1개(`OMP_NUM_THREADS=1`)로 낸 것이다. 스레드 수가 다르면 소수 셋째 자리가 달라질 수 있다. 같은 설정과 시드라도 CPU와 GPU에서는 결과가 조금 다르다. 30번 평균으로 MLP 0.379(CPU)와 0.389(GPU), 1D-CNN 0.405와 0.406, 1D-CNN + Kimodo 0.444와 0.440이었다 (보고서 4.6, 8장). 그래서 짝 비교는 같은 컴퓨터에서 돌린 결과끼리만 한다.

### 재실행 순서 (제공 코드 p1 → p1_2 → p2 → p3 → p4 와 대응)
| 제공 코드 | 이 저장소 | 비고 |
|---|---|---|
| p1_create_raw_keypoints.py | s0_download_sources.py → s1_extract_keypoints.py | 영상 받기와 MediaPipe 좌표. 결과(키포인트)가 저장소에 있어 생략 가능 |
| p1_2_post_processing.py | s1b_postprocess.py | 후처리 좌표는 비교 실험에만 썼다. 1D-CNN에서 차이가 없어서(+0.000) 최종 모델은 원본 좌표를 쓴다 (보고서 4.2) |
| p2_create_dataset.py | s2_build_dataset.py | 같은 윈도우(30프레임, 간격 15), 영상 단위 분리. test 영상은 따로 둔다 |
| p3_train_mlp.py | s6_cv.py, s7_final.py | 클래스 수를 labels.json에서 읽음. MLP(제공 구조)와 1D-CNN |
| p4_predict.py | s89_predict.py, s8_demo_overlay.py | 저장된 모델로 예측, 영상 위에 라벨과 확률 표시 |

나머지 명령(그림, 분석, 추가 연구)은 [`docs/reproduce.md`](docs/reproduce.md)에 순서대로 있다.

## 영상 하나 → BVH (모션 캡처)
6장에서 고른 캡처 파이프라인을 한 명령으로 묶었다 (`mocap/run.py`). MediaPipe 2D, 사람 고르기(COCO YOLOX + 추적 + MediaPipe 겹침), GEM-X 3D, 높이 복원과 공중 판정(규칙 c, 공중 구간 앞뒤 잇기 ce), C1 디딤 판정과 발 미끄러짐 보정, BVH 쓰기 순서다. GVHMR과 SMPL은 쓰지 않아서 비상업 조건이 붙는 부품이 없다.

준비 (전체 실행에만 필요, 후처리만은 `requirements.txt`로 충분하다)
- run.py를 돌리는 환경: `requirements.txt` (MediaPipe, numpy, scipy, pandas, OpenCV).
- GEM-X: github.com/NVlabs/GEM-X 저장소와 가중치, 그 가상환경(PyTorch, CUDA). 설치와 필요한 파일은 `colab/gemx_batch.py` 위쪽 설명과 `docs/mocap/mocap_gemx.md`.
- 사람 검출기: COCO로 학습한 YOLOX-X ONNX (`yolox_x.onnx`, YOLOX 0.1.1rc0 릴리스, Apache-2.0, sha256 c892d7aa...). 저장소에는 넣지 않았다.
- 사람 고르기의 검출을 GPU로 돌리려면 onnxruntime-gpu가 있는 환경이 필요하다. GEM-X 환경에는 CPU 빌드만 있어서, 그 패키지를 그대로 쓰는 별도 가상환경에 onnxruntime-gpu 1.23.2(CUDA 12 빌드)를 얹어 `--track-python`으로 넘겼다(`docs/mocap/mocap_person_speed.md`). 이런 환경이 없으면 `--track-providers cpu`를 준다. 결과는 같고 이 단계가 약 10배 느리다.

```bash
# 전체 (NVIDIA GPU)
python mocap/run.py 영상.mp4 --out out/ --gemx-dir <GEM-X 폴더> --gemx-python <GEM-X 가상환경 python> \
    --track-python <onnxruntime-gpu 환경 python> --detector <yolox_x.onnx>

# 후처리만 (GEM-X 결과가 있을 때, GPU 없이)
python mocap/run.py --from-gemx data/gemx_out/aist/gBR_sBM_c01_d04_mBR0_ch01.npz \
    --mediapipe data/aist_keypoints/fps30/gBR_sBM_cAll_d04_mBR0_ch01.npz --out out/
```
- 결과: `<이름>.bvh` (SOMA 뼈대, 손가락 제외 29관절), `<이름>_mixamo.bvh` (같은 동작을 Mixamo 이름 22관절로. T자세, +Y 위, +Z 앞이라 Mixamo 캐릭터나 Unity Humanoid에 입히기 쉽다. 목 두 마디를 하나로 합쳐 머리 위치가 최대 2cm쯤 다르고 나머지 관절은 같다), `<이름>_preview.mp4` (원본 위에 뼈대를 그린 확인용 영상. 디딘 발은 초록, 아니면 빨강, 공중은 AIR), `<이름>_joints.npz` (MediaPipe 33관절 세계 좌표, 디딤·공중 여부, GEM-X 접촉 확률), `<이름>_report.json` (디딤 비율, 옮긴 양, BVH 왕복 오차, 경고).
- 옵션: `--contact c2` (GEM-X 접촉 확률로 디딤 판정), `--no-select` (한 사람만 나오는 영상), `--fingers`, `--skeletons` (빈 값이면 SOMA만), `--no-preview`, `--stages` (일부 단계만). 중간 결과는 `out/work/`에 남고 다시 돌리면 끝난 단계는 건너뛴다.
- 후처리는 보고서 6.7의 C1F1에 6.4 끝의 높이 규칙 ce를 쓴다. 공중 프레임이 없는 영상은 6.7의 C1F1과 같은 BVH가 나온다 (`tests/test_mocap.py`에서 바이트 단위로 확인).
- 60초 넘는 영상은 GEM-X를 50초 조각으로 나눠 돌리고, 겹친 구간의 세계 좌표로 뒤 조각을 앞 조각에 맞춰 잇는다(`--align-chunks`). 맞추기 전에는 조각 경계에서 골반이 65~243cm 튀었고 맞춘 뒤에는 1~2cm였다 (`results/capture/mocap_chunk_align.md`). 조각마다 따로 나오는 몸 모양·크기는 첫 조각 값으로 하나로 정해 모든 조각에 넣는다(`--shared-shape S2`). 그래서 BVH 뼈 길이가 조각 경계에서 바뀌지 않는다(AIST++ 8시퀀스에서 뼈 길이 흔들림 최대 5.2mm → 0.0003mm, MPJPE 차이 -0.2mm, `results/capture/mocap_shared_shape.md`).
- 카메라는 고정으로 가정한다(기본 `--camera static`). `--camera background`는 GEM-X가 배경 특징점으로 카메라 회전을 추정해 쓰게 한다. AIST++에서 잘라 만든 팬·줌 영상으로 확인했더니 팬의 골반 경로 오차는 1cm 줄었지만 발 미끄러짐은 줄지 않았고, 줌은 좋아지지 않아 기본으로 하지 않았다(`results/capture/mocap_camera.md`).
- 시간 (RTX 5090): 14초짜리 480p 영상이 약 1분(MediaPipe 9초, 사람 고르기 9초, GEM-X 36초, 후처리 1초 미만)이었다. 실제 영상 확인은 `results/capture/mocap_cli_check.md`, `person_speed.md`, 예시 BVH는 `results/bvh/mocap_cli/`.

## 폴더
분류(보고서 1~5장)에 필요한 것과 6장 캡처 추가 연구에 쓴 것을 나눠 적었다.

분류 (1~5장)
```
provided/                      교수님 제공 코드 원본 (수정하지 않음)
sources.csv                    영상 주소·구간·채널·클래스·용도 (원본 영상은 올리지 않음)
scripts/s0~s15, s20_seed_compare, s21b_video_bootstrap, s88~s94, k0~k2, z0, z9, z_*
                               데이터 받기 → 키포인트 → 데이터셋 → 학습·교차검증 → 최종 test → 데모·그림
                               (k0~k2는 Kimodo 합성, z*는 5.7절 Z 실험, s92는 평가 이후 실험, models.py·common.py는 공용)
data/raw_keypoints, test_keypoints   학습·검증 23영상, test 9영상의 MediaPipe 좌표
                               (sources.csv에서 use=no로 뺀 영상 4개의 키포인트도 남아 있음. s2가 데이터셋에서 뺀다)
data/kimodo_raw(_extra)        Kimodo로 만든 합성 발차기
checkpoints/final_*            최종 모델과 비교 모델 (시드 42·43·44)
results/cv/                    교차검증 결과와 짝 비교 표 (*_compare.md)
results/final/<tag>/           test 9영상 결과, 영상별 타임라인
results/figures/, curves/, analysis/   보고서 그림, 학습 곡선, 영상별 분석
results/E1~E4_*/, experiments.md       3.3의 처음 고정 분할 실험
assets/fonts/                  데모 영상 글꼴 (Inter, SIL OFL)
report/                        제출용 보고서 pptx와 미리보기 PDF
```

6장 캡처 추가 연구
```
mocap/                         영상 하나 → BVH 실행 명령 (run.py), 후처리 (postprocess.py), Mixamo 뼈대 변환 (retarget.py), 미리보기 (preview.py)
colab/                         Kimodo, GVHMR, GEM-X를 GPU에서 돌리는 노트북과 스크립트
scripts/s16~s19, s20_two_view, s21_depth_probe, s22~s87
                               정확도 평가, 사람 고르기, 디딤 판정, 카메라 이동 등
data/aist_*, mads_*            정답이 있는 공개 데이터(AIST++, MADS)로 잰 좌표와 정답
data/gvhmr_*, gemx_*, *_hmr*, *_gemx*   GVHMR·GEM-X 추정 결과와 MediaPipe 형식으로 바꾼 좌표
results/capture/, bvh/, track_select/, segments/   캡처 정확도, BVH 예시, 사람 고르기 결과
tests/                         GPU 없이 도는 시험 (사람 고르기, 디딤 판정, mocap)
```

문서 (`docs/`)
```
report_draft.md     보고서 원고 (먼저 읽을 것)
reproduce.md        분류(1~5장)와 6장 일부 숫자를 다시 내는 명령 (6장 나머지 명령은 docs/mocap/ 문서마다 적었다)
process.md          무엇을 왜 바꿨는지 순서대로
experiment_log.md, evaluation_change.md, goals_and_rules.md, progress.md   실험 기록, 평가 방식 변경, 채택 규칙, 진행 상황
course_requirements.md, kimodo_setup.md, model_graph.md                   과제 조건, Kimodo 설치, 모델 구조
mocap/              6장 실험마다의 계획과 결과
plans/              실험 전에 적어 둔 계획 (13주차 계획서 포함)
```

저장소 용량은 약 2.3GB이고 그중 약 1.8GB가 6장 캡처 실험의 추정기 출력(`data/gemx_out` 860MB, `data/gvhmr_out` 700MB, `data/gvhmr_out_stitch` 110MB, `data/aist_keypoints_views` 106MB)이다. 파일 하나는 모두 10MB 이하이고, GPU 없이 6장 숫자를 다시 내는 데 필요해서 같이 올렸다. 분류(1~5장)만 재현할 때는 이 폴더들이 필요 없고, `git clone --depth 1`로 받으면 기록을 빼고 받아 조금 빠르다.

## 외부 데이터·모델 출처
- AIST++ 3D 관절 좌표와 카메라 파라미터: Li, Yang, Ross, Kanazawa, "AI Choreographer: Music Conditioned 3D Dance Generation with AIST++", ICCV 2021. 주석은 Google LLC, CC BY 4.0 (https://google.github.io/aistplusplus_dataset/). `data/aist_gt/`는 그중 30시퀀스의 3D 관절 좌표와 c01 카메라 파라미터만 골라 npz로 바꾼 것이다.
- 영상: AIST Dance Video Database (Tsuchida, Fukayama, Hamasaki, Goto, ISMIR 2019, https://aistdancedb.ongaaccel.jp). 연구용으로 받아 MediaPipe 추출에만 썼고 저장소에는 올리지 않았다. `data/aist_keypoints/`는 그 영상에서 내가 뽑은 관절 좌표다.
- GVHMR: Shen 등, "World-Grounded Human Motion Recovery via Gravity-View Coordinates", SIGGRAPH Asia 2024 (https://github.com/zju3dv/GVHMR, 교육·연구·비영리용). 몸 모델 SMPL, SMPL-X는 각 사이트에 가입해 직접 받아야 하고 재배포할 수 없어서 저장소에 올리지 않는다. 저장소에는 GVHMR이 낸 관절 좌표만 둔다.

## 라이선스
내가 쓴 코드는 MIT (`LICENSE`). 제공 코드(`provided/`), GVHMR을 고친 `colab/gvhmr_batch.py`(비상업 전용), 외부 영상에서 뽑은 데이터는 각자의 조건을 따른다. 부품별 라이선스와 받는 곳은 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). 외부 모델 가중치, SMPL 계열 몸 모델 파일, 원본 영상은 저장소에 넣지 않았다.
