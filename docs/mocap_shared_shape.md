# GEM-X 조각마다 몸 크기 고정(--shared-shape) 계획 (2026-12-06, 결과를 보기 전에 적음)

## 문제

60초 넘는 영상은 `colab/gemx_batch.py --chunk-sec` 로 겹치는 조각으로 나눠 GEM-X를 따로 돌린다(run_chunks). 이때 몸 모양·크기 파라미터(identity_coeffs, scale_params)도 조각마다 따로 나온다. 그래서 이어 붙인 결과에서 조각 경계마다 몸 크기가 바뀌고, BVH 뼈 길이가 최대 3~6mm 흔들리며 왕복 오차가 최대 7.9mm 남았다(results/capture/mocap_chunk_align.md, 0KcjU 5.8mm). 조각 이어 맞추기(--align-chunks)는 세로축 회전과 이동만 맞추므로 이 문제는 그대로다.

## GEM-X 파라미터 형식 (확인한 것)

- run_body_video가 돌려주는 pred_soma_params_incam, pred_soma_params_global은 dict이고 값은 모두 torch.float32 CPU 텐서다. 300프레임 조각에서 body_pose (1,300,228), identity_coeffs (1,300,128), scale_params (1,300,57), global_orient (1,300,3), transl (1,300,3)이었다(AIST++ gBR_sFM_c01_d04_mBR0_ch01의 0초, 10초에서 시작한 10초 조각 두 개로 확인).
- identity_coeffs와 scale_params는 모양으로는 프레임마다 있지만, 한 번 돌린 결과 안에서는 사실상 하나의 값이다. 프레임 사이 표준편차가 최대 2.5e-6(identity), 4.2e-6(scale)이었다. 저장된 기존 결과(data/gemx_out의 npz, (T,128), (T,57))도 프레임 사이 표준편차가 1e-5 정도였다.
- incam과 global의 identity_coeffs, scale_params는 완전히 같았다(차이 최대 0).
- 같은 영상이라도 시작 시각이 다른 조각은 값이 다르다. 위 두 조각의 scale_params 앞 세 값이 (1, 0.9987, 0.9695)와 (1, 0.9978, 0.9811)이었다. 이미 조각으로 나눠 돌린 MADS 태극권 결과(data/gemx_out/mads, 조각 2개)에서도 조각 사이 차이가 scale_params 최대 0.003, identity_coeffs 최대 0.04였다.
- GEM-X의 MotionGeometry는 이 두 값을 (B,D)로 받으면 모든 프레임에 같은 값을 쓰고 (B,T,D)로 받으면 프레임마다 쓴다. (1,300,128)을 넣은 관절과 첫 프레임 값 (1,128)을 넣은 관절의 차이는 최대 0.003mm였다.
- run_chunks의 merge는 (1,L,...) 모양 값을 프레임마다 고른 조각에서 가져오므로, 지금은 이어 붙인 identity_coeffs, scale_params가 조각 경계에서 바뀐다.

## 고친 것 (MIT, colab/gemx_batch.py 의 run_chunks 안)

- `--shared-shape S1|S2` 옵션을 더했다. 주지 않으면 전과 같다.
- 모든 조각을 돌린 뒤, 조각마다 identity_coeffs와 scale_params의 프레임 평균을 그 조각의 값으로 본다. incam 값을 쓴다(global과 같다).
  - S1: 프레임 수로 가중한 조각 평균. 조각 길이는 모두 L로 같으므로, 가중치는 그 조각에서 최종 결과로 고른 프레임 수(chunk_of_frame에서 그 조각인 프레임 수)로 한다.
  - S2: 첫 조각 값.
- 정한 값을 모든 조각의 incam·global 파라미터에 원래 모양 그대로 채워 넣고 geometry(params)로 카메라 좌표·세계 좌표 관절을 다시 구한다. 그다음 --align-chunks 가 있으면 맞추기를 한다. 그래서 맞추기도 같은 몸 크기의 관절로 한다.
- 저장: shared_shape(방법), chunk_identity_coeffs (조각 수,128), chunk_scale_params (조각 수,57) 조각마다 원래 값, shared_identity_coeffs, shared_scale_params 정한 값.
- 시험: tests/test_mocap.py 의 test_gemx_chunk_shared_shape. 조각마다 몸 크기가 1.00, 1.04, 0.95인 가짜 GEM-X를 만들고, 끄면 뼈 길이가 조각마다 다르고, S1, S2, S1 + 맞추기를 켜면 모든 프레임의 뼈 길이가 같고 기대한 값(S1 가중 평균, S2 첫 조각)인지 본다.

## 정답으로 재기

### 시퀀스와 입력

- AIST++ 정답이 있는 30초 넘는 시퀀스 8개: aist 의 gBR_sFM_c01_d04_mBR0_ch01, aist_new 의 gBR_sFM_c01_d04_mBR1_ch02, gBR_sFM_c01_d06_mBR4_ch20, gHO_sFM_c01_d19_mHO0_ch01, gKR_sFM_c01_d28_mKR0_ch01, aist_jump 의 gBR_sFM_c01_d06_mBR4_ch18, gKR_sFM_c01_d30_mKR4_ch19, gWA_sFM_c01_d26_mWA4_ch12. 30fps로 959~1438프레임이다.
- 영상(c01, 10M)은 s16과 같은 주소에서 저장소 밖(C:/3DMoCap/ss_work)에 받는다.
- 상자: 모두 같은 상자로 돌린다. 첫 시퀀스는 data/gemx_boxes/aist_sel 의 것을 쓰고, 나머지 7개는 같은 설정(s60 `--rule mp --stitch`, COCO yolox_x.onnx, `--providers cuda --prefetch 4`)으로 새로 만든다. 이 7개는 data/gemx_boxes에 상자가 없다.

### 다섯 가지 설정

`--chunk-sec 20` (600프레임)으로 일부러 나눈다. run_chunks는 겹침 300프레임 이상이 되게 조각 수를 정하므로 959프레임은 조각 3개, 1438프레임은 조각 4개가 된다. 모두 `--boxes-from` 으로 같은 상자, `--save-contact`.

- (0) 조각 없이 한 번에 (`--chunk-sec` 없음). 기존 data/gemx_out 결과와 같은지도 본다. 첫 시퀀스는 같은 상자로 돌린 data/gemx_out/aist_sel 과 비교하고, 나머지 7개는 기존 결과(aist_new, aist_jump)가 GEM-X 기본 검출로 돌린 것이라 상자 차이를 포함한 비교가 된다.
- (1) 조각, 맞추기 없음
- (2) 조각 + `--align-chunks`
- (3) (2) + `--shared-shape S1`
- (4) (2) + `--shared-shape S2`

설정마다 gemx_batch.py를 따로 돌린다. 같은 프로세스가 동시에 돌지 않게 하고, 돌릴 때마다 --work 폴더를 따로 준다.

### 지표

평가 스크립트는 scripts/s73_shared_shape_eval.py 로 새로 쓴다. 지표 정의는 기존 스크립트를 그대로 부른다.

- MPJPE, PA-MPJPE, 가속도 오차: s29와 같다. s22_hybrid.evaluate의 G0(GEM-X 카메라 좌표 관절을 MediaPipe 33관절 자리로 바꾼 것, 몸 12관절, 엉덩이 중심, MediaPipe가 검출한 프레임).
- 세계 좌표 지표: G0의 골반 높이 RMSE(GEM-X 세계 좌표 그대로)와 이동 경로 RMSE(s71과 같은 정의. 골반 x-z 경로를 정답 경로에 2D 강체로 맞춘 뒤 RMSE, s36.rigid2d_rmse). 조각 경계에서 세계 좌표가 튀면 이 둘이 커진다.
- BVH: mocap/postprocess.process 를 거친 보고 파일의 offset_spread_mm(뼈 오프셋의 프레임 간 표준편차 최대, BVH 뼈 길이 흔들림)과 bvh_roundtrip_err_mean_mm, bvh_roundtrip_err_max_mm. MediaPipe npz를 같이 넣어 C1 판정을 쓴다(run.py와 같다).
- 조각 경계의 골반 한 프레임 이동: chunk_of_frame이 바뀐 첫 프레임에서 GEM-X joints_global 0번 관절의 한 프레임 이동 [cm]. 시퀀스마다 경계 중 최대값. (0)은 같은 프레임 번호에서 잰 값을 참고로 적는다.
- 골반 높이 RMSE(후처리 뒤): postprocess.solve의 최종 세계 좌표(높이 복원 ce + C1 + F1)로 s22와 같은 식.
- 발 미끄러짐: s71과 같은 정의(s22.foot_slide, 정답이 디딤인 연속 프레임에서 발목 수평 속도 [cm/s]). postprocess.solve의 최종 세계 좌표로 잰다.
- 시퀀스 8개 평균과, 비교마다 시퀀스 짝 차이의 평균과 부트스트랩 95% 구간(s17.paired, 1만 번, 시드 0)을 적는다.

### 기준 (미리 적음)

- --align-chunks 확인: (2)가 (1)보다 세계 좌표 지표(골반 높이 RMSE G0, 이동 경로 RMSE)와 경계 이동이 좋을 것. 세 값 모두 8개 평균이 (1)보다 작으면 확인한 것으로 본다.
- 몸 크기 고정 채택: (3) 또는 (4)가 뼈 길이 흔들림(offset_spread_mm)을 8개 시퀀스 모두에서 1mm 아래로 줄이고, MPJPE가 (2)보다 +1mm 넘게 나빠지지 않을 것(짝 차이 평균 ≤ +1mm). 둘 다 통과하면 MPJPE 평균이 낮은 쪽을 고른다. 둘 다 통과하지 못하면 채택하지 않고 run.py와 README는 그대로 둔다.
- 참고: (2)~(4)와 (0)의 차이(짝 차이)를 모든 지표에 적는다. 조각으로 나누는 것 자체의 손해를 보기 위해서다. 판정에는 쓰지 않는다.

## 실제 긴 영상 확인: MADS 태극권

- MADS 태극권 6개(Taichi_S1~S6, 주 카메라 C0)를 (2)와 채택한 설정으로 다시 돌려 s50_mads_eval 지표(MPJPE, PA-MPJPE, 가속도 오차, 골반 높이 RMSE, 발 미끄러짐)와 BVH 뼈 길이 흔들림을 비교한다. 기존 data/gemx_out/mads 는 맞추기 없이 `--chunk-sec 50`으로 돌린 것(1600프레임, 조각 2개, 시작 0과 100)이라, 같은 `--chunk-sec 50`을 쓴다.
- 기존 결과와 같게 상자는 GEM-X 기본 검출로 두고, 두 설정이 같은 조건이 되게 한다.
- 영상은 s50_mads_fetch로 저장소 밖에 다시 받아 만든다. 정답과 MediaPipe 키포인트는 저장소의 data/mads_gt, data/mads_keypoints 를 그대로 쓴다.
- 이 확인은 판정 기준이 아니라, 채택한 설정이 실제 긴 영상에서 정확도를 해치지 않는지 보는 것이다. MPJPE 차이가 +1mm를 넘으면 결과에 적고 채택을 다시 생각한다.

## 정리

- 결과는 results/capture/mocap_shared_shape.md, .json 에 둔다.
- 기준을 통과하면 mocap/run.py 가 `--shared-shape` 를 넘기게 하고 README 의 조각 문장을 고친다. mocap/postprocess.py 의 조각 경고 문장도 몸 크기를 고정한 결과에서는 맞게 바꾼다.
- 영상, 상자, 임시 폴더는 저장소에 넣지 않고 끝나면 지운다.
