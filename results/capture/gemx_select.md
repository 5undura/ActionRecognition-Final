# GEM-X 사람 고르기와 추적 잇기 (s60 + gemx_batch --boxes-from)

계획과 기록: `docs/mocap/mocap_gemx_select.md`.

## 발차기 32개 영상: s24 어긋남 비율

- 20% 넘는 영상: 기존 7개 → 고르기 2개. 평균 16.3% → 3.9%.
- 주 기준(20% 넘는 영상 0~1개, 평균 감소): 아님

| split | 클래스 | 영상 | 기존 | 고르기 | 트랙 수 | 넓이와 다른 트랙 | 이은 프레임 | 보간 프레임 |
|---|---|---|---|---|---|---|---|---|
| raw_keypoints | front_kick | 8gKvAQPWbKE_95.7-125.5 | 16.0% | 16.2% | 1 | 0 | 0 | 0 |
| raw_keypoints | front_kick | BSUPraGS_vo_307-321.8 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | front_kick | D01r29wCzwI_265-355.0 | 0.0% | 0.0% | 2 | 0 | 0 | 0 |
| raw_keypoints | front_kick | Fm79KIjEWnk_77-125.0 | 0.0% | 0.0% | 1 | 0 | 0 | 3 |
| raw_keypoints | front_kick | J9-rbwBuPas_671.4-751.9 | 62.0% | 49.2% | 7 | 0 | 272 | 519 |
| raw_keypoints | front_kick | jmZgJXwHNQY_107-120.0 | 0.0% | 0.0% | 5 | 0 | 0 | 0 |
| raw_keypoints | front_kick | JqMfO09FZ-A_53.2-70.0 | 0.0% | 0.0% | 2 | 0 | 0 | 0 |
| raw_keypoints | front_kick | lq5NkYgVprQ_261-290.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | front_kick | rDAIlfTFDqU_11-20.6 | 85.2% | 0.4% | 7 | 0 | 131 | 0 |
| raw_keypoints | roundhouse_kick | 8lBPVBXWejA_202.7-217.6 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | bmTVYlFzEyI_149.6-200.2 | 30.6% | 3.6% | 14 | 1 | 1020 | 22 |
| raw_keypoints | roundhouse_kick | BZmIA4Sseco_18.1-39.9 | 0.0% | 0.0% | 7 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | J787Ia8Lxy4_17-69.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | mCq88uV_JpA_19-33.0 | 95.2% | 0.0% | 3 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | OX5FS_E6xs0_295-304.9 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | YANw1yTjDeY_222-312.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | tornado_kick | dJcLrZRc1Bc_115-150.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | tornado_kick | f-IQXcHxYeo_182.3-220.0 | 3.4% | 0.0% | 2 | 0 | 368 | 0 |
| raw_keypoints | tornado_kick | oU3yIVx0qK0_9-99.0 | 0.0% | 0.0% | 7 | 0 | 1472 | 360 |
| raw_keypoints | tornado_kick | oVhVn1Qm9M0_232-322.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | tornado_kick | RlxAAeqyAmA_38-52.0 | 48.4% | 21.3% | 8 | 1 | 113 | 53 |
| raw_keypoints | tornado_kick | SB7yobt82GA_14-46.0 | 0.0% | 0.0% | 3 | 0 | 0 | 0 |
| raw_keypoints | tornado_kick | Y1rmsLtq96Y_186-218.0 | 0.0% | 0.0% | 4 | 0 | 0 | 0 |
| test_keypoints | front_kick | AL09XBAL4i8_143.2-196.5 | 8.2% | 11.5% | 7 | 0 | 497 | 273 |
| test_keypoints | front_kick | HbwytHgSwkY_40.9-63.8 | 19.1% | 0.0% | 4 | 0 | 160 | 1 |
| test_keypoints | front_kick | ygieODPCCxs_507.5-515.5 | 0.0% | 0.0% | 4 | 1 | 24 | 77 |
| test_keypoints | roundhouse_kick | dGQuQbhrFKo_26.4-44.2 | 45.6% | 0.0% | 10 | 1 | 419 | 3 |
| test_keypoints | roundhouse_kick | f8G9l5L7T24_8-14.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| test_keypoints | roundhouse_kick | FPozpj1QVaA_37.7-43.5 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| test_keypoints | roundhouse_kick | fWlibj8awtI_99.2-133.8 | 9.9% | 7.1% | 9 | 1 | 0 | 789 |
| test_keypoints | tornado_kick | 2KQ0vEB4oNk_195.1-218.0 | 14.8% | 0.4% | 14 | 0 | 379 | 73 |
| test_keypoints | tornado_kick | RHvPB8NLPsg_8-17.0 | 84.4% | 15.6% | 24 | 1 | 0 | 48 |

20%를 넘게 남은 영상 (어긋난 프레임 구간, MediaPipe 프레임 번호, 5프레임 이상):

- J9-rbwBuPas_671.4-751.9: 47-95;329-333;407-412;423-429;540-544;548-552;559-564;585-599;619-625;688-701;814-818;820-824;879-886;890-896;913-993;1013-1029;1055-1065;1142-1148;1185-1189;1333-1337;1393-1402;1427-1449;1465-1479;1579-1592;1620-1942;1949-1984;2012-2043;2077-2098;2129-2163
- RlxAAeqyAmA_38-52.0: 231-307

## AIST++ 30시퀀스 (c01) [mm]

| 방법 | MPJPE | PA-MPJPE | n |
|---|---|---|---|
| (a) 기존 (HumanArt, 넓이) | 62.65 | 39.99 | 30 |
| (b) COCO YOLOX, 넓이 | 62.34 | 38.89 | 30 |
| (c) COCO YOLOX + 고르기 + 잇기 | 62.34 | 38.89 | 30 |

- (b) − (a) 검출기만: MPJPE -0.31 [-0.86, +0.26] (n=30), PA-MPJPE -1.10 [-1.59, -0.63] (n=30)
- (c) − (a) 전체: MPJPE -0.31 [-0.86, +0.26] (n=30), PA-MPJPE -1.10 [-1.59, -0.63] (n=30)
- (c) − (b) 고르기·잇기만: MPJPE +0.00 [-0.00, +0.00] (n=30), PA-MPJPE +0.00 [-0.00, +0.00] (n=30)
- R1 ((c) − (a) 상한 ≤ +1mm): 맞음
- R2 ((b) − (a) 상한 ≤ +1mm): 맞음

## 처리 시간

- s60_aist_sel: videos 30, frames 10434, sec 7608, sec_per_frame 0.729, changed 0, stitched_videos 0
- s60_sel: videos 63, frames 69663, sec 16886, sec_per_frame 0.242, changed 9, stitched_videos 21
- gemx_aist: videos 30, frames 10434, sec 2565, sec_per_frame 0.246, peak_vram_gb 4.34, gpu NVIDIA GeForce RTX 5090
- gemx_aist_coco: videos 30, frames 10434, sec 1031, sec_per_frame 0.099, peak_vram_gb 4.34, gpu NVIDIA GeForce RTX 5090
- gemx_aist_sel: videos 30, frames 10434, sec 1265, sec_per_frame 0.121, peak_vram_gb 4.34, gpu NVIDIA GeForce RTX 5090
- gemx_sel: videos 32, frames 31935, sec 1581, sec_per_frame 0.05, peak_vram_gb 4.34, gpu NVIDIA GeForce RTX 5090
