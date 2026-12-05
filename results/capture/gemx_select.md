# GEM-X 사람 고르기와 추적 잇기 (s60 + gemx_batch --boxes-from)

계획과 기록: `docs/mocap_gemx_select.md`.

## 발차기 31개 영상: s24 어긋남 비율

- 20% 넘는 영상: 기존 5개 → 고르기 1개. 31개 평균 10.3% → 1.3%.
- 주 기준(20% 넘는 영상 0~1개, 평균 감소): 맞음

| split | 클래스 | 영상 | 기존 | 고르기 | 트랙 수 | 넓이와 다른 트랙 | 이은 프레임 | 보간 프레임 |
|---|---|---|---|---|---|---|---|---|
| raw_keypoints | front_kick | aWjz5NgzhTw_39-63.0 | 8.9% | 1.4% | 4 | 0 | 390 | 0 |
| raw_keypoints | front_kick | D01r29wCzwI_265-355.0 | 0.0% | 0.0% | 2 | 0 | 0 | 0 |
| raw_keypoints | front_kick | Fm79KIjEWnk_77-125.0 | 0.0% | 0.0% | 1 | 0 | 0 | 3 |
| raw_keypoints | front_kick | jmZgJXwHNQY_107-120.0 | 0.0% | 0.0% | 5 | 0 | 0 | 0 |
| raw_keypoints | front_kick | lq5NkYgVprQ_261-290.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | front_kick | U3KxTSadA7A_20-69.0 | 0.0% | 0.0% | 1 | 0 | 0 | 1 |
| raw_keypoints | roundhouse_kick | Bp_QVO7kYtg_100-172.0 | 0.0% | 0.0% | 3 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | cFXQbE_EHwc_70-130.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | J787Ia8Lxy4_17-69.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | mCq88uV_JpA_19-33.0 | 95.2% | 0.0% | 3 | 0 | 0 | 0 |
| raw_keypoints | roundhouse_kick | PrAARwust9M_33-74.0 | 6.8% | 0.1% | 3 | 0 | 446 | 0 |
| raw_keypoints | roundhouse_kick | rERjXT_2xTo_54-79.0 | 24.6% | 1.3% | 7 | 0 | 503 | 0 |
| raw_keypoints | roundhouse_kick | YANw1yTjDeY_222-312.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | tornado_kick | b0kc_Xu7qQQ_8-47.0 | 0.6% | 0.6% | 2 | 0 | 0 | 75 |
| raw_keypoints | tornado_kick | dJcLrZRc1Bc_115-150.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | tornado_kick | oU3yIVx0qK0_9-99.0 | 0.0% | 0.0% | 7 | 0 | 1472 | 360 |
| raw_keypoints | tornado_kick | oVhVn1Qm9M0_232-322.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| raw_keypoints | tornado_kick | RlxAAeqyAmA_38-52.0 | 48.4% | 21.3% | 8 | 1 | 113 | 53 |
| raw_keypoints | tornado_kick | SB7yobt82GA_14-46.0 | 0.0% | 0.0% | 3 | 0 | 0 | 0 |
| raw_keypoints | tornado_kick | Y1rmsLtq96Y_186-218.0 | 0.0% | 0.0% | 4 | 0 | 0 | 0 |
| test_keypoints | front_kick | 0KcjUUnD7Fg_75-165.0 | 30.4% | 0.2% | 8 | 0 | 1054 | 0 |
| test_keypoints | front_kick | _oZ9_3FFnZs_52-77.0 | 0.0% | 0.0% | 1 | 0 | 0 | 78 |
| test_keypoints | front_kick | l8m06qzbQPo_164-190.0 | 0.1% | 0.1% | 3 | 0 | 204 | 0 |
| test_keypoints | roundhouse_kick | 8fIblMEcMec_26-32.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| test_keypoints | roundhouse_kick | BBSV6f2JNEA_35-59.0 | 0.0% | 0.0% | 4 | 0 | 62 | 45 |
| test_keypoints | roundhouse_kick | f8G9l5L7T24_8-14.0 | 0.0% | 0.0% | 1 | 0 | 0 | 0 |
| test_keypoints | tornado_kick | D3kQzD361uY_62-76.0 | 0.0% | 0.0% | 1 | 0 | 0 | 11 |
| test_keypoints | tornado_kick | RHvPB8NLPsg_8-17.0 | 84.4% | 15.6% | 24 | 1 | 0 | 48 |
| test2_keypoints | front_kick | qSnCZkCyn4A_40-100.0 | 2.1% | 0.0% | 4 | 0 | 492 | 0 |
| test2_keypoints | roundhouse_kick | fxLBRXaq0Vs_3-28.0 | 16.8% | 0.9% | 32 | 1 | 586 | 3 |
| test2_keypoints | roundhouse_kick | NAzzpTtQE50_120-200.0 | 0.0% | 0.0% | 2 | 0 | 0 | 0 |

20%를 넘게 남은 영상 (어긋난 프레임 구간, MediaPipe 프레임 번호, 5프레임 이상):

- RlxAAeqyAmA_38-52.0: 231-307

## 추가 확인: 새로 받은 파일로 기존 설정 (a)

| 영상 | 실험 E | 새 파일 (a) | 차이 |
|---|---|---|---|
| jmZgJXwHNQY_107-120.0 | 0.0% | 0.0% | +0.0%p |
| mCq88uV_JpA_19-33.0 | 95.2% | 95.2% | -0.0%p |
| rERjXT_2xTo_54-79.0 | 24.6% | 24.6% | -0.0%p |
| RlxAAeqyAmA_38-52.0 | 48.4% | 48.4% | +0.0%p |
| 0KcjUUnD7Fg_75-165.0 | 30.4% | 30.6% | +0.2%p |
| f8G9l5L7T24_8-14.0 | 0.0% | 0.0% | +0.0%p |
| RHvPB8NLPsg_8-17.0 | 84.4% | 84.4% | -0.0%p |

- 재현(7개 모두 5%p 이내, 20% 기준 분류 같음): 맞음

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
- s60_sel: videos 31, frames 37728, sec 9783, sec_per_frame 0.259, changed 3, stitched_videos 10
- gemx_aist: videos 30, frames 10434, sec 2565, sec_per_frame 0.246, peak_vram_gb 4.34, gpu NVIDIA GeForce RTX 5090
- gemx_aist_coco: videos 30, frames 10434, sec 1031, sec_per_frame 0.099, peak_vram_gb 4.34, gpu NVIDIA GeForce RTX 5090
- gemx_aist_sel: videos 30, frames 10434, sec 1265, sec_per_frame 0.121, peak_vram_gb 4.34, gpu NVIDIA GeForce RTX 5090
- gemx_sel: videos 31, frames 37728, sec 1921, sec_per_frame 0.051, peak_vram_gb 4.34, gpu NVIDIA GeForce RTX 5090
