# 사람 고르기(s60) 빠르게 하기 결과

만든 스크립트: 임시 비교 스크립트 (설명은 docs/mocap/mocap_person_speed.md). 설정 이름: CPU = 기본값(예전 동작), G = --providers cuda, GP = --providers cuda --prefetch 4.

## 환경

- gemx_env: onnxruntime 1.32.0 (CPU 빌드), providers=['AzureExecutionProvider','CPUExecutionProvider'], torch 2.11.0+cu128, Python 3.11.9
- gemx_ort_env: gemx_env 위에 onnxruntime-gpu 1.23.2 (CUDA 12)를 얹은 별도 venv. onnxruntime-gpu 1.32.0은 CUDA 13 DLL(cublasLt64_13.dll)이 없어 CUDA provider가 켜지지 않았다
- gpu: RTX 5090, 드라이버 610.88
- detector: yolox_x.onnx sha256 c892d7aaf1c4746d8a4d675bec669a4db4f434b4ee1efb654bc9b353379c7c55

## 1단계 단계별 시간 (RlxAAeqyAmA_38-52.0, 420프레임)

| 단계 | CPU 초 | CPU ms/프레임 | CUDA 초 | CUDA ms/프레임 |
|---|---|---|---|---|
| load_detector | 0.589 | 1.4 | 0.471 | 1.12 |
| rewrite_video | 1.102 | 2.62 | 1.087 | 2.59 |
| clip_frames(normalize_video) | 0.728 | 1.73 | 0.754 | 1.8 |
| frame_read(VideoFrames[i]) | 0.928 | 2.21 | 0.837 | 1.99 |
| detect_preprocess | 0.541 | 1.29 | 0.502 | 1.19 |
| detect_onnx_run | 65.19 | 155.21 | 6.056 | 14.42 |
| detect_postprocess | 0.228 | 0.54 | 0.212 | 0.51 |
| ByteTracker.update | 1.225 | 2.92 | 0.362 | 0.86 |
| select_stitch_fill | 0.002 | 0.0 | 0.002 | 0.0 |

저장된 상자와 차이: CPU 최대 0.0px, CUDA 최대 0.4892578125px, 두 경우 모두 source가 같았다.

## 전체 시간 (영상 하나 전체 = 작업 폴더 준비부터 npz 저장까지)

| 묶음 | 영상 | 프레임 | 저장된 실행 검출 초 | CPU 검출 초 | CPU 전체 초 | G 전체 초 | GP 검출 초 | GP 전체 초 | CPU ms/프레임 | GP ms/프레임 | 배수 G | 배수 GP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sel | 31 | 37728 | 9782.8 | 6146.1 | 6369.9 | 795.7 | 394.2 | 613.3 | 168.8 | 16.3 | 8.0 | 10.4 |
| aist_sel | 30 | 10434 | 7608.5 | 1759.6 | 1960.6 | 403.9 | 119.1 | 321.2 | 187.9 | 30.8 | 4.9 | 6.1 |

저장된 실행의 검출 시간은 다른 작업과 GPU·CPU를 나눠 쓰던 때 잰 값이라 CPU 기준으로는 이번에 다시 잰 CPU 값을 쓴다.

## 2단계 기준별 값

| 설정 | 묶음 | 비교 대상 | 고른 트랙 상자 최대 차이 px | 1px 넘는 프레임 | 최소 IoU | source 같음 | 트랙 구성 같음 |
|---|---|---|---|---|---|---|---|
| CPU | sel | 저장된 상자 | 42.9146 | 1747 | - | 예 | 아니오 (점수 반올림 1곳) |
| G | sel | 저장된 상자 | 42.921 | 1789 | - | 예 | 아니오 (점수 반올림 1곳) |
| GP | sel | 저장된 상자 | 42.921 | 1789 | - | 예 | 아니오 (점수 반올림 1곳) |
| G | sel | 새 CPU 출력 | 11.9943 | 44 | 0.9448 | 예 | 예 |
| GP | sel | 새 CPU 출력 | 11.9943 | 44 | 0.9448 | 예 | 예 |
| CPU | aist_sel | 저장된 상자 | 0.0 | 0 | - | 예 | 예 |
| G | aist_sel | 저장된 상자 | 1.4169 | 1 | - | 예 | 예 |
| GP | aist_sel | 저장된 상자 | 1.4169 | 1 | - | 예 | 예 |
| G | aist_sel | 새 CPU 출력 | 1.4169 | 1 | 0.9946 | 예 | 예 |
| GP | aist_sel | 새 CPU 출력 | 1.4169 | 1 | 0.9946 | 예 | 예 |

## GP와 새 CPU 출력의 상자가 1px 넘게 다른 영상

| 묶음 | 영상 | 프레임 | 고른 트랙 최대 차이 px | 1px 넘는 프레임 | 최소 IoU | source 같음 | 트랙 구성 같음 |
|---|---|---|---|---|---|---|---|
| sel | test2\roundhouse_kick\NAzzpTtQE50_120-200.0.mp4 | 2398 | 6.0331 | 4 | 0.9448 | 예 | 예 |
| sel | test2\roundhouse_kick\fxLBRXaq0Vs_3-28.0.mp4 | 750 | 0.3078 | 2 | 0.9892 | 예 | 예 |
| sel | test\front_kick\0KcjUUnD7Fg_75-165.0.mp4 | 2698 | 6.9376 | 5 | 0.971 | 예 | 예 |
| sel | test\front_kick\_oZ9_3FFnZs_52-77.0.mp4 | 625 | 1.1633 | 1 | 0.9929 | 예 | 예 |
| sel | test\roundhouse_kick\BBSV6f2JNEA_35-59.0.mp4 | 600 | 11.9943 | 3 | 0.9612 | 예 | 예 |
| sel | train\front_kick\D01r29wCzwI_265-355.0.mp4 | 2697 | 3.9869 | 7 | 0.9855 | 예 | 예 |
| sel | train\front_kick\U3KxTSadA7A_20-69.0.mp4 | 1225 | 5.4985 | 6 | 0.9836 | 예 | 예 |
| sel | train\front_kick\aWjz5NgzhTw_39-63.0.mp4 | 720 | 0.4761 | 1 | 0.9909 | 예 | 예 |
| sel | train\front_kick\jmZgJXwHNQY_107-120.0.mp4 | 325 | 2.2797 | 1 | 0.9892 | 예 | 예 |
| sel | train\front_kick\lq5NkYgVprQ_261-290.0.mp4 | 869 | 1.3015 | 2 | 0.9887 | 예 | 예 |
| sel | train\roundhouse_kick\Bp_QVO7kYtg_100-172.0.mp4 | 2157 | 1.0208 | 1 | 0.9959 | 예 | 예 |
| sel | train\roundhouse_kick\J787Ia8Lxy4_17-69.0.mp4 | 1558 | 1.983 | 3 | 0.9886 | 예 | 예 |
| sel | train\roundhouse_kick\PrAARwust9M_33-74.0.mp4 | 983 | 1.2429 | 1 | 0.9884 | 예 | 예 |
| sel | train\roundhouse_kick\YANw1yTjDeY_222-312.0.mp4 | 2697 | 3.9706 | 3 | 0.9846 | 예 | 예 |
| sel | train\tornado_kick\dJcLrZRc1Bc_115-150.0.mp4 | 1050 | 1.2626 | 1 | 0.9932 | 예 | 예 |
| sel | train\tornado_kick\oU3yIVx0qK0_9-99.0.mp4 | 2700 | 0.2467 | 1 | 0.9945 | 예 | 예 |
| sel | train\tornado_kick\oVhVn1Qm9M0_232-322.0.mp4 | 2700 | 5.1301 | 2 | 0.9795 | 예 | 예 |
| aist_sel | gBR_sFM_c01_d04_mBR0_ch01.mp4 | 1438 | 1.4169 | 1 | 0.9946 | 예 | 예 |

## 영상별 시간 (sel)

| 영상 | 프레임 | CPU 검출 초 | CPU 전체 초 | G 전체 초 | GP 전체 초 | CPU ms/프레임 | GP ms/프레임 | 배수 |
|---|---|---|---|---|---|---|---|---|
| test2\front_kick\qSnCZkCyn4A_40-100.0.mp4 | 1800 | 292.3 | 307.3 | 41.2 | 32.9 | 170.7 | 18.3 | 9.3 |
| test2\roundhouse_kick\NAzzpTtQE50_120-200.0.mp4 | 2398 | 399.4 | 412.0 | 48.0 | 36.7 | 171.8 | 15.3 | 11.2 |
| test2\roundhouse_kick\fxLBRXaq0Vs_3-28.0.mp4 | 750 | 121.8 | 127.6 | 17.2 | 13.4 | 170.1 | 17.9 | 9.5 |
| test\front_kick\0KcjUUnD7Fg_75-165.0.mp4 | 2698 | 435.3 | 446.1 | 55.4 | 39.7 | 165.3 | 14.7 | 11.2 |
| test\front_kick\_oZ9_3FFnZs_52-77.0.mp4 | 625 | 101.4 | 104.8 | 12.9 | 9.8 | 167.7 | 15.7 | 10.7 |
| test\front_kick\l8m06qzbQPo_164-190.0.mp4 | 779 | 125.5 | 130.0 | 16.5 | 12.7 | 166.9 | 16.3 | 10.2 |
| test\roundhouse_kick\8fIblMEcMec_26-32.0.mp4 | 150 | 24.7 | 26.2 | 3.6 | 3.0 | 174.7 | 20.0 | 8.7 |
| test\roundhouse_kick\BBSV6f2JNEA_35-59.0.mp4 | 600 | 98.9 | 103.1 | 13.2 | 10.2 | 171.8 | 17.0 | 10.1 |
| test\roundhouse_kick\f8G9l5L7T24_8-14.0.mp4 | 180 | 30.4 | 32.4 | 4.6 | 3.8 | 180.0 | 21.1 | 8.5 |
| test\tornado_kick\D3kQzD361uY_62-76.0.mp4 | 350 | 56.7 | 59.9 | 8.5 | 6.7 | 171.1 | 19.1 | 8.9 |
| test\tornado_kick\RHvPB8NLPsg_8-17.0.mp4 | 270 | 47.1 | 50.4 | 7.2 | 6.2 | 186.7 | 23.0 | 8.1 |
| train\front_kick\D01r29wCzwI_265-355.0.mp4 | 2697 | 439.7 | 452.3 | 52.6 | 39.3 | 167.7 | 14.6 | 11.5 |
| train\front_kick\Fm79KIjEWnk_77-125.0.mp4 | 1440 | 233.5 | 242.6 | 31.4 | 24.4 | 168.5 | 16.9 | 9.9 |
| train\front_kick\U3KxTSadA7A_20-69.0.mp4 | 1225 | 198.9 | 207.0 | 26.8 | 20.8 | 169.0 | 17.0 | 10.0 |
| train\front_kick\aWjz5NgzhTw_39-63.0.mp4 | 720 | 117.4 | 123.8 | 17.1 | 13.6 | 171.9 | 18.9 | 9.1 |
| train\front_kick\jmZgJXwHNQY_107-120.0.mp4 | 325 | 52.8 | 55.4 | 7.8 | 5.9 | 170.5 | 18.2 | 9.4 |
| train\front_kick\lq5NkYgVprQ_261-290.0.mp4 | 869 | 140.8 | 147.5 | 20.0 | 15.8 | 169.7 | 18.2 | 9.3 |
| train\roundhouse_kick\Bp_QVO7kYtg_100-172.0.mp4 | 2157 | 346.6 | 356.7 | 42.7 | 33.0 | 165.4 | 15.3 | 10.8 |
| train\roundhouse_kick\J787Ia8Lxy4_17-69.0.mp4 | 1558 | 250.0 | 259.7 | 33.6 | 26.0 | 166.7 | 16.7 | 10.0 |
| train\roundhouse_kick\PrAARwust9M_33-74.0.mp4 | 983 | 158.4 | 166.2 | 22.9 | 18.3 | 169.1 | 18.6 | 9.1 |
| train\roundhouse_kick\YANw1yTjDeY_222-312.0.mp4 | 2697 | 434.0 | 445.9 | 52.7 | 39.9 | 165.3 | 14.8 | 11.2 |
| train\roundhouse_kick\cFXQbE_EHwc_70-130.0.mp4 | 1800 | 293.4 | 305.1 | 39.1 | 30.5 | 169.5 | 16.9 | 10.0 |
| train\roundhouse_kick\mCq88uV_JpA_19-33.0.mp4 | 336 | 54.1 | 56.2 | 7.4 | 5.6 | 167.3 | 16.7 | 10.0 |
| train\roundhouse_kick\rERjXT_2xTo_54-79.0.mp4 | 750 | 120.7 | 125.3 | 16.0 | 12.4 | 167.1 | 16.5 | 10.1 |
| train\tornado_kick\RlxAAeqyAmA_38-52.0.mp4 | 420 | 66.3 | 68.2 | 7.2 | 6.2 | 162.4 | 14.8 | 11.0 |
| train\tornado_kick\SB7yobt82GA_14-46.0.mp4 | 767 | 123.9 | 131.5 | 18.8 | 15.5 | 171.4 | 20.2 | 8.5 |
| train\tornado_kick\Y1rmsLtq96Y_186-218.0.mp4 | 959 | 154.3 | 163.0 | 23.4 | 18.8 | 170.0 | 19.6 | 8.7 |
| train\tornado_kick\b0kc_Xu7qQQ_8-47.0.mp4 | 975 | 156.3 | 163.9 | 22.4 | 17.8 | 168.1 | 18.3 | 9.2 |
| train\tornado_kick\dJcLrZRc1Bc_115-150.0.mp4 | 1050 | 167.2 | 173.9 | 23.0 | 17.8 | 165.6 | 17.0 | 9.8 |
| train\tornado_kick\oU3yIVx0qK0_9-99.0.mp4 | 2700 | 449.3 | 459.5 | 50.6 | 38.3 | 170.2 | 14.2 | 12.0 |
| train\tornado_kick\oVhVn1Qm9M0_232-322.0.mp4 | 2700 | 455.0 | 466.4 | 51.9 | 38.3 | 172.7 | 14.2 | 12.2 |

## 영상별 시간 (aist_sel)

| 영상 | 프레임 | CPU 검출 초 | CPU 전체 초 | G 전체 초 | GP 전체 초 | CPU ms/프레임 | GP ms/프레임 | 배수 |
|---|---|---|---|---|---|---|---|---|
| gBR_sBM_c01_d04_mBR0_ch01.mp4 | 360 | 63.0 | 71.1 | 16.0 | 12.7 | 197.5 | 35.3 | 5.6 |
| gBR_sBM_c01_d04_mBR1_ch03.mp4 | 320 | 53.5 | 60.5 | 13.5 | 10.7 | 189.1 | 33.4 | 5.7 |
| gBR_sBM_c01_d04_mBR2_ch02.mp4 | 288 | 49.1 | 55.0 | 11.7 | 9.3 | 191.0 | 32.3 | 5.9 |
| gBR_sBM_c01_d04_mBR3_ch01.mp4 | 262 | 46.3 | 52.2 | 11.2 | 8.9 | 199.2 | 34.0 | 5.9 |
| gBR_sBM_c01_d04_mBR3_ch09.mp4 | 262 | 43.3 | 48.9 | 10.8 | 8.5 | 186.6 | 32.4 | 5.8 |
| gBR_sBM_c01_d05_mBR0_ch09.mp4 | 360 | 60.2 | 66.6 | 13.5 | 10.7 | 185.0 | 29.7 | 6.2 |
| gBR_sBM_c01_d05_mBR1_ch08.mp4 | 320 | 54.2 | 60.3 | 12.2 | 9.4 | 188.4 | 29.4 | 6.4 |
| gBR_sBM_c01_d05_mBR4_ch07.mp4 | 240 | 40.0 | 45.4 | 10.0 | 7.9 | 189.2 | 32.9 | 5.7 |
| gBR_sBM_c01_d05_mBR5_ch06.mp4 | 222 | 36.9 | 41.9 | 9.2 | 7.6 | 188.7 | 34.2 | 5.5 |
| gBR_sBM_c01_d06_mBR2_ch05.mp4 | 288 | 48.3 | 53.6 | 11.1 | 8.6 | 186.1 | 29.9 | 6.2 |
| gBR_sBM_c01_d06_mBR3_ch03.mp4 | 262 | 43.4 | 48.2 | 9.8 | 7.5 | 184.0 | 28.6 | 6.4 |
| gBR_sBM_c01_d06_mBR4_ch02.mp4 | 240 | 40.0 | 44.6 | 9.3 | 7.1 | 185.8 | 29.6 | 6.3 |
| gBR_sBM_c01_d06_mBR5_ch01.mp4 | 222 | 37.0 | 41.2 | 8.6 | 6.6 | 185.6 | 29.7 | 6.2 |
| gBR_sBM_c01_d06_mBR5_ch10.mp4 | 222 | 37.1 | 41.6 | 8.8 | 6.5 | 187.4 | 29.3 | 6.4 |
| gBR_sFM_c01_d04_mBR0_ch01.mp4 | 1438 | 241.1 | 266.0 | 52.2 | 41.7 | 185.0 | 29.0 | 6.4 |
| gBR_sFM_c01_d06_mBR5_ch21.mp4 | 885 | 146.7 | 163.3 | 33.1 | 26.3 | 184.5 | 29.7 | 6.2 |
| gHO_sBM_c01_d19_mHO0_ch01.mp4 | 262 | 44.1 | 48.9 | 10.0 | 7.9 | 186.6 | 30.2 | 6.2 |
| gHO_sBM_c01_d21_mHO5_ch10.mp4 | 213 | 37.0 | 41.2 | 8.3 | 6.5 | 193.4 | 30.5 | 6.3 |
| gJB_sBM_c01_d07_mJB0_ch01.mp4 | 360 | 60.2 | 66.8 | 14.0 | 10.9 | 185.6 | 30.3 | 6.1 |
| gJB_sBM_c01_d09_mJB5_ch10.mp4 | 222 | 39.2 | 43.4 | 8.6 | 6.7 | 195.5 | 30.2 | 6.5 |
| gJS_sBM_c01_d01_mJS0_ch01.mp4 | 360 | 61.1 | 69.1 | 14.5 | 12.0 | 191.9 | 33.3 | 5.8 |
| gKR_sBM_c01_d28_mKR0_ch01.mp4 | 360 | 60.1 | 66.5 | 13.3 | 10.9 | 184.7 | 30.3 | 6.1 |
| gKR_sBM_c01_d30_mKR5_ch10.mp4 | 222 | 37.0 | 41.2 | 8.5 | 6.8 | 185.6 | 30.6 | 6.1 |
| gLH_sBM_c01_d16_mLH0_ch01.mp4 | 360 | 64.1 | 70.9 | 14.2 | 11.5 | 196.9 | 31.9 | 6.2 |
| gLH_sBM_c01_d18_mLH5_ch10.mp4 | 222 | 36.9 | 41.5 | 8.8 | 7.1 | 186.9 | 32.0 | 5.8 |
| gLO_sBM_c01_d13_mLO0_ch01.mp4 | 360 | 59.5 | 66.5 | 14.1 | 11.3 | 184.7 | 31.4 | 5.9 |
| gMH_sBM_c01_d22_mMH0_ch01.mp4 | 360 | 60.6 | 67.5 | 13.8 | 11.4 | 187.5 | 31.7 | 5.9 |
| gMH_sBM_c01_d24_mMH5_ch10.mp4 | 222 | 38.1 | 42.4 | 8.7 | 7.0 | 191.0 | 31.5 | 6.1 |
| gPO_sBM_c01_d10_mPO0_ch01.mp4 | 360 | 60.5 | 66.4 | 12.8 | 10.2 | 184.4 | 28.3 | 6.5 |
| gWA_sBM_c01_d25_mWA0_ch01.mp4 | 360 | 61.1 | 67.9 | 13.3 | 11.0 | 188.6 | 30.6 | 6.2 |

## mocap/run.py 다시 돌리기 (RlxAAeqyAmA_38-52.0)

| 단계 | 지난번 초 | 이번 초 |
|---|---|---|
| MediaPipe | 9.2 | 9.4 |
| 사람 고르기 | 68.0 | 9.3 |
| GEM-X | 26.8 | 36.3 |
| 후처리 | 0.5 | 0.5 |
| 전체 | 105 | 56 |
