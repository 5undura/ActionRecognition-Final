# E: GEM-X 좌표로 분류기 학습

> 12/9 이전의 기록이다. 여기 나오는 발차기 영상 수(31·34개 등)와 분류기 숫자는 태권도 영상만으로 데이터셋을 바꾸기 전 것이다. 새 데이터(32영상) 숫자는 `docs/report_draft.md`에 있다. AIST++·MADS처럼 정답이 있는 데이터의 숫자는 데이터셋 변경과 관계없다.

이 문서에만 기록한다. `report_draft.md`, `experiment_log.md`, `process.md`, `progress.md`, 기존 `mocap_*.md`는 고치지 않는다. 최종 모델과 test/test2 평가는 바꾸지 않는다.

## 계획 (실행 전에 적음, 2026-12-04)

### 왜 하는가
AIST++ 30시퀀스에서 잰 몸 12관절 위치 오차(MPJPE)는 GEM-X 62.6mm, GVHMR 85.1mm, MediaPipe 126.0mm였다(`docs/mocap/mocap_gemx.md`). 실험 H·S·T에서는 GVHMR 좌표로 분류기를 학습하면 MediaPipe 좌표보다 발차기 윈도우 balanced accuracy가 올랐다(T: MLP +0.067, CNN +0.040, CNN+합성 +0.051). 캡처가 더 정확한 GEM-X 좌표를 넣으면 분류도 더 나아지는지 확인한다.

### 가설
GEM-X 좌표로 학습한 분류기는 MediaPipe 좌표와 GVHMR 좌표(사람 고르기 적용본, T)로 학습한 것보다 발차기 윈도우 balanced accuracy가 높다.

### 바꾸는 것 (한 가지)
분류기 입력 좌표만 GEM-X로 바꾼다. 모델, 학습 설정, 데이터 나눔, 시드, 발차기 윈도우 판정은 S·T와 같다.

### 준비
- 영상: 드라이브 `MoCap/videos`(train/test/test2 아래 클래스 폴더). 발차기 영상 34개 중 `sources.csv`의 use=no 3개(vFVL81miTgQ, CeLD84vV5S0, VGdFB19ILq8)를 건너뛰어 31개를 돌린다. 드라이브에 남아 있는 목록 밖 영상 Bp_QVO7kYtg_45-56도 건너뛴다. 영상은 커밋하지 않고 끝나면 지운다.
- GEM-X 환경: GEM-X를 설치했던 컴퓨터가 이 PC가 아니어서, `docs/mocap/mocap_gemx.md`의 설치 기록대로 이 PC에 다시 설치한다. GEM-X 커밋 4aef145, torch 2.11.0+cu128, 같은 가중치(sha256 앞 16자리를 기록과 대조)와 SOMA-X v0.3.3 자산을 쓴다. 이 PC에는 Python 3.11이 없어서 3.12로 만든다. 차이가 생기면 결과에 적는다.
- 분류 환경: S·T를 돌린 저장소 `.venv`가 이 PC에 남아 있지 않다. torch 2.11.0+cu128, numpy 1.26.4로 새로 만든다(`C:\3DMoCap\cls_env`). 본 실행 전에 환경 확인(아래)을 한다.

### 만드는 것과 바꾸는 것 (기본 동작은 그대로)
- `colab/gemx_batch.py`: `--recursive`(아래 폴더까지 찾고 `--out` 아래에 같은 폴더 구조로 저장)와 `--skip`(이름에 이 글자가 든 영상 건너뜀)을 추가한다. 주지 않으면 지금처럼 한 폴더의 mp4만 본다. 영상 다시 쓰기(OpenCV로 읽고 30fps, libx264 crf 17), 고정 카메라(`camera.mode = static`), GEM-X 프레임 수와 다시 쓴 영상의 프레임 수가 다르면 멈추는 확인은 그대로다.
- 출력: `data/gemx_out/{train,test,test2}/<클래스>/<영상>.npz`.
- `scripts/s28_gemx_to_mediapipe.py`: `--kicks`를 추가한다. 주면 `data/gemx_out/{train,test,test2}`을 읽어 `data/raw_keypoints_gemx`, `test_keypoints_gemx`, `test2_keypoints_gemx`에 저장한다. 이때 s18(GVHMR)과 같이 같은 영상의 MediaPipe npz에 있는 프레임만 남긴다. 그래야 s2가 자르는 윈도우가 `data/dataset`과 1:1로 같아진다. 주지 않으면 지금처럼 AIST만 변환한다. 출력 폴더 옵션만으로는 프레임 맞추기가 안 돼서 이 옵션이 필요하다.
- `scripts/s2_build_dataset.py`: `--source gemx`를 추가한다(입력 `data/*_keypoints_gemx`, 출력 `data/dataset_gemx`).
- 새 스크립트가 필요하면 `s31_`로 시작한다. 어긋난 프레임 비율은 `s24_track_mismatch.py --hmr-suffix _gemx`가 그대로 계산하므로 새로 만들지 않는다.

### 확인 (단계마다, 다르면 멈추고 원인을 적음)
1. 프레임: 영상마다 GEM-X 출력 프레임 수 = 30fps로 다시 쓴 영상의 프레임 수(gemx_batch가 확인). 변환 뒤 GEM-X 프레임 번호가 MediaPipe npz의 프레임 번호를 모두 포함해야 한다(s28이 빠진 프레임 수를 찍음).
2. 좌표 방향: s28이 찍는 MediaPipe 대비 축 상관이 세 축 모두 양수.
3. 사람 확인: s24와 같은 정의(화면 좌표에서 두 엉덩이 중심 거리가 몸길이의 0.5배를 넘는 프레임의 비율)로 31개 영상의 표를 만든다. 20%를 넘는 영상은 이름을 적는다.
4. 데이터셋: `dataset_gemx`의 train/val/test 윈도우 수, `y_*`, `g_*`, `videos.json`이 `data/dataset`과 같아야 한다. 다르면 멈추고 원인을 적는다.
5. 분류 환경: 새 환경으로 T_H1 설정을 그대로 다시 돌려(태그 E0_T_H1_check, `dataset_hmr`) 30번 모두 T_H1_mlp_hmr과 같은 숫자인지 본다. 같으면 S·T 결과를 그대로 기준으로 쓴다. 다르면 기준 6개(S_R0, S_R7, S_K1, T_H1~H3)를 이 환경에서 다시 돌려(E0_ 태그) 그것과 비교하고, 그렇게 했다고 적는다.

### 분류 비교
- 방식은 S·T와 같다. GPU 결정적 실행(`--deterministic --device cuda`), 시드 42~51 × 겹 배정 3 = 30번(`--fold-repeats 3`), 발차기 윈도우 판정은 원본 좌표로 고정(`--kick-from dataset`), `--save-preds`.
- 태그와 설정
  - E_H1_mlp_gemx: `--model mlp --dataset dataset_gemx`
  - E_H2_cnn_gemx: `--model cnn --dataset dataset_gemx`
  - E_H3_cnn_gemx_synth: `--model cnn --dataset dataset_gemx --synth synth_keypoints`
- 짝 비교(`scripts/s20_seed_compare.py --out E_compare`)
  - MediaPipe 입력 대비: S_R0_mlp → E_H1, S_R7_cnn → E_H2, S_K1_synth → E_H3
  - GVHMR 입력(T) 대비: T_H1_mlp_hmr → E_H1, T_H2_cnn_hmr → E_H2, T_H3_cnn_hmr_synth → E_H3

### 지표와 판단 기준
- 지표: 발차기 윈도우 balanced accuracy, 같은 겹 배정·시드끼리 30쌍의 짝 차이 평균, 오른 횟수, 부트스트랩 95% 구간(s20).
- 판단은 설정마다 따로 한다.
  - 95% 구간 전체가 0 위이면 "GEM-X 입력이 더 낫다".
  - 구간이 0을 지나면 "차이를 확인하지 못했다".
  - 구간 전체가 0 아래이면 "GEM-X 입력이 더 나쁘다".
- 가설은 GVHMR(T) 대비 세 설정 모두 구간이 0 위일 때 맞았다고 본다. MediaPipe 대비는 같이 적는다.

### 사람을 잘못 잡은 영상 (사전에 정한 처리)
- 본 결과는 31개 영상을 모두 넣은 것이다.
- 어긋난 프레임 비율이 20%를 넘는 영상이 있으면 사후 결과를 하나 더 낸다. 그 영상들을 `s2_build_dataset.py --drop`으로 빼고 `--name drop20`으로 원본(`dataset_drop20`), GVHMR(`dataset_hmr_drop20`), GEM-X(`dataset_gemx_drop20`) 데이터셋을 만든다. 같은 방식으로 9개 설정(기준 6개와 E 3개, 태그 끝에 `_drop20`, `--kick-from dataset_drop20`)을 다시 돌려 같은 짝 비교를 `results/cv/E_compare_drop20.md`에 낸다. 사후 결과는 참고로만 쓰고 판단은 본 결과로 한다.
- 20%를 넘는 영상이 없으면 사후 결과는 만들지 않는다.

### 미리 예상
- AIST++에서 GEM-X가 GVHMR보다 정확했으므로 E_H는 T_H보다 조금 높을 것이다. 다만 T에서 GVHMR을 고친 효과가 0.02 안쪽이었고 분류에 필요한 정보는 이미 GVHMR 좌표에 대부분 있을 수 있으므로, GVHMR 대비 차이는 작고(0.03 안쪽) 구간이 0을 지날 가능성이 크다.
- MediaPipe 대비는 T와 비슷하게 구간이 0 위일 것이다.
- GEM-X는 사람 검출기와 고르는 방법이 GVHMR과 다르므로, 여러 사람이 나오는 영상(RlxAAeqyAmA, RHvPB8NLPsg, rERjXT_2xTo 등)에서 다른 사람을 잡을 수 있다.

### 기록할 것
- GPU 이름, torch 버전, 영상별 처리 시간과 피크 VRAM(gemx_batch의 log.csv), 분류 실행 시간.

### 멈춤 규칙
- GEM-X 설정(카메라 모드, 초점거리, 검출기)과 판단 기준, 20% 기준은 결과를 보고 바꾸지 않는다.
- 분류 평가는 설정마다 한 번만 돌린다. test 8영상과 test2는 보지 않는다(s6은 교차검증만 한다).
- `data/gemx_out`이 150MB를 넘으면 관절 좌표만 올린다. `*_keypoints_gemx`는 `git add -f`로 올린다. 끝나면 영상과 임시 폴더를 지운다.

### 코드 확인 (실행 전)
- `s28_gemx_to_mediapipe.py`를 옵션 없이 AIST 30시퀀스에 다시 돌린 결과는 저장소의 `data/aist_keypoints_gemx/fps30`과 모든 배열이 같았다(임시 폴더에서 비교).

## 결과

### 분류 환경 확인 (E0)
- 새 환경: `C:\3DMoCap\cls_env`, Python 3.12.10, torch 2.11.0+cu128, numpy 1.26.4, scikit-learn 포함, GPU NVIDIA GeForce RTX 5090, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- T_H1 설정을 그대로 다시 돌린 E0_T_H1_check(30번)는 겹 배정은 T_H1_mlp_hmr과 같았지만 30번 모두 숫자가 달랐다. 발차기 윈도우 balanced accuracy 차이는 실행마다 -0.039~+0.076, 평균 +0.010이었다(T_H1 0.433, E0 0.443).
- 같은 새 환경에서 두 번 돌린 결과(시드 42~44 × 겹 배정 3, 9번)는 모든 숫자가 같았다. 그래서 코드가 아니라 환경 차이(Python 버전, CUDA 라이브러리 세부 버전 등)로 결과가 조금 바뀐 것으로 봤다.
- 계획에 정한 대로 기준 6개를 새 환경에서 다시 돌려 E0_ 태그로 저장했고, 짝 비교는 E0 기준으로 한다. T_H1 기준은 설정이 같은 E0_T_H1_check를 그대로 쓴다.
- 처음 시도에서 s6의 기본 시드가 42~44뿐이라 9번만 돌았다. S·T와 같게 `--seeds 42 43 44 45 46 47 48 49 50 51`을 직접 주고 다시 돌렸다. 윈도우 콘솔 기본 인코딩(cp949)으로 결과 json을 읽다 멈추는 일이 있어 `PYTHONUTF8=1`로 돌렸다. 실행마다 끝에 s6이 `results/cv`의 모든 json을 모아 요약표를 만들다가 `summary`가 없는 json에서 멈췄는데(KeyError), 태그별 json과 preds는 그 전에 저장된다.

| 기준 | 옛 환경 평균 | 새 환경(E0) 평균 | 실행 시간(초) |
|---|---|---|---|
| S_R0_mlp → E0_S_R0_mlp | 0.3667 | 0.3649 | 157 |
| S_R7_cnn → E0_S_R7_cnn | 0.4144 | 0.4140 | 323 |
| S_K1_synth → E0_S_K1_synth | 0.4394 | 0.4401 | 584 |
| T_H1_mlp_hmr → E0_T_H1_check | 0.4333 | 0.4433 | 176 |
| T_H2_cnn_hmr → E0_T_H2_cnn_hmr | 0.4546 | 0.4587 | 295 |
| T_H3_cnn_hmr_synth → E0_T_H3_cnn_hmr_synth | 0.4905 | 0.4920 | 586 |

(발차기 윈도우 balanced accuracy, 30번 평균)

### GEM-X 실행 준비에서 바뀐 점
- 가중치 sha256 앞 16자리 다섯 개와 Hugging Face 리비전(nvidia/GEM-X b111f2d, nvidia/SOMA-X v0.3.3 d281db2)이 모두 `docs/mocap/mocap_gemx.md`의 기록과 같았다. GEM-X 환경은 Python 3.12.10, torch 2.11.0+cu128이고 numpy는 기록(2.4.6)과 달리 2.5.4가 설치됐다.
- GEM-X는 한 번에 60초까지만 처리한다(`normalize_video`가 60초 넘는 영상을 거부). 발차기 영상 31개 중 4개(D01r29wCzwI_265-355, YANw1yTjDeY_222-312, oVhVn1Qm9M0_232-322, oU3yIVx0qK0_9-99)가 90초라 첫 실행이 멈췄다. 계획에 없던 일이라 `colab/gemx_batch.py`에 `--chunk-sec` 옵션을 추가했다(주지 않으면 지금처럼 멈춘다). 60초가 넘는 영상은 30fps로 다시 쓴 영상을 60초 조각으로 나누되 조각끼리 10초 이상 겹치게 하고(90초 영상은 0~60초, 30~90초), 프레임마다 조각 가운데에 더 가까운 쪽 결과를 쓴다. 조각마다 프레임 수가 60초 분량과 다르면 멈춘다. 분류에 쓰는 카메라 좌표 관절은 고정 카메라라 조각끼리 같은 좌표계다. 세계 좌표(joints_global)는 조각마다 원점이 달라 이어지지 않을 수 있는데, 분류 데이터셋은 카메라 좌표로 만든 `data`만 쓴다.
- D01r29wCzwI_265-355로 먼저 시험했다. 조각 2개(시작 프레임 0, 897), 2697프레임으로 다시 쓴 영상과 1:1이었고, 겹친 903프레임에서 두 조각의 카메라 좌표 관절 평균 거리는 중앙값 23.7mm(5~95% 8.6~69.8mm, 최대 162.8mm)여서 다른 사람으로 바뀐 구간은 없었다. 처리 시간 1718초(겹친 구간을 두 번 돌려 프레임당 0.637초), 피크 VRAM 4.3GB. 이 결과를 그대로 쓰고 나머지 30개를 `--chunk-sec 60`으로 돌린다.

### GEM-X 실행 (31개 영상)
- 환경: GPU NVIDIA GeForce RTX 5090(드라이버 610.88), GEM-X 환경 torch 2.11.0+cu128, `colab/gemx_batch.py --recursive --chunk-sec 60`, 고정 카메라.
- 31개 영상, 37,728프레임을 모두 처리했다. 처리 시간은 합쳐서 3.76시간이었고, 프레임당 0.20~0.88초였다. 앞쪽 12개는 0.45~0.88초로 느렸고 뒤쪽 19개는 0.20초 안팎이었다. 피크 VRAM은 모든 영상에서 4.3GB였다. 영상별 값은 `data/gemx_out/log.csv`에 있다.
- 중간에 윈도우 업데이트로 컴퓨터가 다시 시작돼 실행이 끊겼다. 같은 명령으로 다시 돌렸고 끝난 영상은 건너뛰었다.
- 90초 영상 4개는 2조각으로 돌렸다. 겹친 구간에서 두 조각의 관절 거리 중앙값은 D01r29wCzwI 23.7mm, 0KcjUUnD7Fg 51.4mm, YANw1yTjDeY 3.3mm, oU3yIVx0qK0 39.4mm, oVhVn1Qm9M0 7.7mm였다(0KcjUUnD7Fg는 test 폴더의 90초 영상이다).
- 모든 영상에서 GEM-X 프레임 수가 30fps로 다시 쓴 영상의 프레임 수와 같았다.
- `data/gemx_out`이 기존 AIST 결과까지 합쳐 204MB로 150MB를 넘었다. 그래서 이번 31개는 관절 좌표(joints_incam, joints_global, joint_names), K, 프레임 번호, 조각 정보, 처리 기록만 남기고 SOMA 회전·이동 값(incam_*, global_*)은 빼서 올렸다(126MB에서 61MB). 뺀 값까지 든 원래 파일은 저장소 밖 `C:\3DMoCap\gemx_kicks_full`에 두었다.

### MediaPipe 형식 변환 (s28 --kicks)
- `data/raw_keypoints_gemx`(20개), `test_keypoints_gemx`(8개), `test2_keypoints_gemx`(3개)를 만들었다. 모든 영상에서 MediaPipe npz의 프레임이 GEM-X 프레임 안에 있었고, GEM-X에만 있는 프레임(MediaPipe가 사람을 못 찾은 프레임)은 뺐다.
- 축 상관 확인에서 한 영상이 기준을 통과하지 못했다. RHvPB8NLPsg_8-17(test, tornado_kick)은 x -0.09, z -0.01로 음수였고 화면 거리 중앙값이 687px이었다. 아래 사람 확인에서 이 영상은 84.4% 프레임이 어긋나 GEM-X가 다른 사람을 잡은 것으로 봤다. 좌표 변환 문제가 아니므로 멈추지 않고, 계획에 정한 사람 확인 처리(사후 결과)로 다뤘다. 나머지 30개는 세 축 상관이 모두 양수였다(x 0.34~0.99, y 0.67~1.00, z 0.18~0.86).

### 사람 확인 (MediaPipe 대비 어긋난 프레임 비율)
`s24_track_mismatch.py --hmr-suffix _gemx`로 계산했다(`results/gemx_track_mismatch.csv`).

| 폴더 | 클래스 | 영상 | 어긋난 비율 |
|---|---|---|---|
| raw | front_kick | aWjz5NgzhTw_39-63 | 8.9% |
| raw | front_kick | D01r29wCzwI_265-355 | 0.0% |
| raw | front_kick | Fm79KIjEWnk_77-125 | 0.0% |
| raw | front_kick | jmZgJXwHNQY_107-120 | 0.0% |
| raw | front_kick | lq5NkYgVprQ_261-290 | 0.0% |
| raw | front_kick | U3KxTSadA7A_20-69 | 0.0% |
| raw | roundhouse_kick | Bp_QVO7kYtg_100-172 | 0.0% |
| raw | roundhouse_kick | cFXQbE_EHwc_70-130 | 0.0% |
| raw | roundhouse_kick | J787Ia8Lxy4_17-69 | 0.0% |
| raw | roundhouse_kick | mCq88uV_JpA_19-33 | 95.2% |
| raw | roundhouse_kick | PrAARwust9M_33-74 | 6.8% |
| raw | roundhouse_kick | rERjXT_2xTo_54-79 | 24.6% |
| raw | roundhouse_kick | YANw1yTjDeY_222-312 | 0.0% |
| raw | tornado_kick | b0kc_Xu7qQQ_8-47 | 0.6% |
| raw | tornado_kick | dJcLrZRc1Bc_115-150 | 0.0% |
| raw | tornado_kick | oU3yIVx0qK0_9-99 | 0.0% |
| raw | tornado_kick | oVhVn1Qm9M0_232-322 | 0.0% |
| raw | tornado_kick | RlxAAeqyAmA_38-52 | 48.4% |
| raw | tornado_kick | SB7yobt82GA_14-46 | 0.0% |
| raw | tornado_kick | Y1rmsLtq96Y_186-218 | 0.0% |
| test | front_kick | 0KcjUUnD7Fg_75-165 | 30.5% |
| test | front_kick | _oZ9_3FFnZs_52-77 | 0.0% |
| test | front_kick | l8m06qzbQPo_164-190 | 0.1% |
| test | roundhouse_kick | 8fIblMEcMec_26-32 | 0.0% |
| test | roundhouse_kick | BBSV6f2JNEA_35-59 | 0.0% |
| test | roundhouse_kick | f8G9l5L7T24_8-14 | 0.0% |
| test | tornado_kick | D3kQzD361uY_62-76 | 0.0% |
| test | tornado_kick | RHvPB8NLPsg_8-17 | 84.4% |
| test2 | front_kick | qSnCZkCyn4A_40-100 | 2.1% |
| test2 | roundhouse_kick | fxLBRXaq0Vs_3-28 | 16.8% |
| test2 | roundhouse_kick | NAzzpTtQE50_120-200 | 0.0% |

- 20%를 넘는 영상은 5개였다: mCq88uV_JpA_19-33(95.2%), RHvPB8NLPsg_8-17(84.4%), RlxAAeqyAmA_38-52(48.4%), 0KcjUUnD7Fg_75-165(30.5%), rERjXT_2xTo_54-79(24.6%). 미리 예상한 여러 사람 영상 3개(RlxAAeqyAmA, RHvPB8NLPsg, rERjXT_2xTo)가 모두 들어갔다.
- 0KcjUUnD7Fg는 90초라 2조각으로 돌린 영상이고 겹친 구간 관절 거리 중앙값(51.4mm)도 다른 90초 영상보다 컸다.
- 계획대로 본 결과는 31개를 모두 넣어 내고, 이 5개를 뺀 사후 결과(drop20)를 따로 낸다.

### 데이터셋
- `s2_build_dataset.py --source gemx`로 `data/dataset_gemx`를 만들었다(train 1458, val 103, test 355 윈도우). `data/dataset`과 비교해 X의 모양, `y_*`, `g_*`, `videos.json`이 모두 같았다.
- 사후 결과용으로 5개 영상을 `--drop`으로 빼고 `--name drop20`으로 `dataset_drop20`, `dataset_hmr_drop20`, `dataset_gemx_drop20`을 만들었다(셋 다 train 1206, val 262, test 160 윈도우). 세 데이터셋의 `y_*`, `g_*`, `videos.json`이 서로 같았다. 영상이 빠지면서 val로 가는 영상이 바뀌어 val 윈도우 수가 103에서 262로 늘었다.

### 분류 비교 결과 (본 결과, 31개 영상 모두)
- 세 설정을 계획대로 30번씩 돌렸다(GPU NVIDIA GeForce RTX 5090, torch 2.11.0+cu128, 결정적 실행). 실행 시간은 E_H1 149초, E_H2 290초, E_H3 581초였다. 표 전체는 `results/cv/E_compare.md`에 있다.
- 지표는 발차기 윈도우 balanced accuracy이고, 짝 차이는 같은 겹 배정·시드끼리 30쌍의 차이다.

| 기준 → GEM-X | 기준 평균 | GEM-X 평균 | 짝 차이 평균 | 오른 횟수 | 95% 구간 | 판단 |
|---|---|---|---|---|---|---|
| E0_S_R0_mlp → E_H1_mlp_gemx | 0.365 | 0.437 | +0.072 | 26/30 | [+0.054, +0.090] | GEM-X 입력이 더 낫다 |
| E0_S_R7_cnn → E_H2_cnn_gemx | 0.414 | 0.453 | +0.039 | 22/30 | [+0.020, +0.059] | GEM-X 입력이 더 낫다 |
| E0_S_K1_synth → E_H3_cnn_gemx_synth | 0.440 | 0.453 | +0.013 | 20/30 | [-0.003, +0.029] | 차이를 확인하지 못했다 |
| E0_T_H1_check → E_H1_mlp_gemx | 0.443 | 0.437 | -0.006 | 15/30 | [-0.021, +0.008] | 차이를 확인하지 못했다 |
| E0_T_H2_cnn_hmr → E_H2_cnn_gemx | 0.459 | 0.453 | -0.005 | 13/30 | [-0.018, +0.009] | 차이를 확인하지 못했다 |
| E0_T_H3_cnn_hmr_synth → E_H3_cnn_gemx_synth | 0.492 | 0.453 | -0.039 | 6/30 | [-0.055, -0.023] | GEM-X 입력이 더 나쁘다 |

- 가설은 맞지 않았다. GVHMR(T) 입력 대비 MLP와 CNN은 차이를 확인하지 못했고, CNN+합성은 GEM-X 입력이 0.039 더 낮았다.
- MediaPipe 입력 대비로는 MLP(+0.072)와 CNN(+0.039)에서 GEM-X 입력이 더 나았다. 이는 T에서 GVHMR 입력으로 본 결과와 비슷한 크기다. CNN+합성에서는 차이를 확인하지 못했다.
- 클래스별로 보면 GEM-X 입력은 GVHMR 입력보다 돌려차기 재현율은 조금 높고(예: CNN 0.42 대 0.39) 돌개차기차기는 낮았다(0.68 대 0.71). CNN+합성에서는 앞차기가 0.31로 GVHMR의 0.42보다 크게 낮았다.
- 미리 예상한 것과 비교하면, MediaPipe 대비는 예상대로였고 GVHMR 대비는 "조금 높을 것"이라는 예상과 달리 같거나 낮았다. AIST++에서 관절 위치가 더 정확했던 것이 이 데이터의 분류 성능으로 이어지지 않았다. 사람 확인 표에서 GEM-X가 다른 사람을 잡은 영상이 5개 있었던 것이 한 원인일 수 있어 아래 사후 결과를 같이 봤다.

### 사후 결과 (20% 넘는 영상 5개를 뺀 것, 참고용)
- 5개 영상(mCq88uV_JpA, RHvPB8NLPsg, RlxAAeqyAmA, 0KcjUUnD7Fg, rERjXT_2xTo)을 빼고 9개 설정을 다시 돌렸다(`--kick-from dataset_drop20`). 표 전체는 `results/cv/E_compare_drop20.md`에 있다. 실행 시간은 설정마다 137~576초였다.

| 기준 → GEM-X | 기준 평균 | GEM-X 평균 | 짝 차이 평균 | 오른 횟수 | 95% 구간 |
|---|---|---|---|---|---|
| E0_S_R0_mlp_drop20 → E_H1_mlp_gemx_drop20 | 0.357 | 0.379 | +0.022 | 20/30 | [+0.007, +0.036] |
| E0_S_R7_cnn_drop20 → E_H2_cnn_gemx_drop20 | 0.390 | 0.373 | -0.017 | 9/30 | [-0.035, +0.001] |
| E0_S_K1_synth_drop20 → E_H3_cnn_gemx_synth_drop20 | 0.421 | 0.412 | -0.009 | 11/30 | [-0.026, +0.009] |
| E0_T_H1_check_drop20 → E_H1_mlp_gemx_drop20 | 0.373 | 0.379 | +0.006 | 19/30 | [-0.005, +0.018] |
| E0_T_H2_cnn_hmr_drop20 → E_H2_cnn_gemx_drop20 | 0.390 | 0.373 | -0.017 | 11/30 | [-0.034, -0.001] |
| E0_T_H3_cnn_hmr_synth_drop20 → E_H3_cnn_gemx_synth_drop20 | 0.441 | 0.412 | -0.030 | 8/30 | [-0.047, -0.012] |

- 사람을 잘못 잡은 영상을 빼도 GEM-X 입력이 GVHMR 입력보다 나아지지 않았다. CNN과 CNN+합성은 구간이 0 아래였다. 그래서 본 결과에서 GEM-X가 GVHMR을 넘지 못한 것을 사람 잘못 잡기만으로 설명하기는 어렵다고 봤다.
- 5개 영상을 빼면 모든 설정의 점수가 0.02~0.08 내려갔고 MediaPipe 대비 이득도 줄었다. 빠진 영상은 돌려차기 2개, 돌개차기차기 2개, 앞차기 1개였고 val 구성도 바뀌었다. 특히 돌려차기 재현율이 모든 설정에서 0.08~0.21로 크게 낮아져서, 이 사후 결과의 절대 점수는 본 결과와 직접 비교하지 않는다.
- 판단은 계획대로 본 결과로 한다. GEM-X 좌표로 바꾸면 MediaPipe 좌표보다는 분류가 나아지지만(MLP, CNN) GVHMR 좌표보다 나아진다는 근거는 없었다. 최종 모델과 test/test2 평가는 바꾸지 않았다.

### 정리
- 영상(zip과 푼 폴더), GEM-X 작업 폴더와 임시 폴더를 지웠다. GEM-X 환경(`C:\3DMoCap\gemx_env`, `C:\3DMoCap\GEM-X`)과 분류 환경(`C:\3DMoCap\cls_env`), 회전·이동 값까지 든 GEM-X 원래 출력(`C:\3DMoCap\gemx_kicks_full`)은 남겨 두었다.
